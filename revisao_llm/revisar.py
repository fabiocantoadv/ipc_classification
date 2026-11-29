"""Etapas 1 e 2 — revisão dos candidatos do preditor por uma LLM com acesso à IPC (servidor compatível com a API
da OpenAI, p. ex. vLLM ou SGLang).

Etapa 1: a LLM lê o pedido (título, resumo, reivindicações) e os candidatos do preditor, com títulos e notas da IPC
         2026.01, e reordena as subclasses e os grupos principais. Só pode escolher entre os candidatos.
Etapa 2: para os G primeiros grupos da etapa 1, a LLM recebe a árvore de subgrupos (hierarquia em pontos) e recomenda
         até 5 subgrupos. Códigos que não estão na árvore mostrada são descartados.

Cada pedido vira uma linha no JSONL de saída (respostas brutas, tokens e tempo incluídos); rodar de novo continua de
onde parou.

Cliente no padrão do patenteia_search (pi-homol): mesmas variáveis do semantic_api/.env
(QUERY_BUILDER_LLM_BASE_URL, QUERY_BUILDER_LLM_MODEL, EXAME_LLM_*), modelo ibict-llm, sem proxies, temperatura 0,2,
raciocínio desligado, response_format json_object com novas tentativas em HTTP 400, prompt de até 20 mil caracteres.

Teste do servidor (com a VPN):
    python revisao_llm/revisar.py --testar
    # outro servidor: --url http://HOST:PORTA  --modelo NOME  (ou as variáveis acima; chave em EXAME_LLM_API_KEY)

Revisão de 100 pedidos do teste:
    python revisao_llm/revisar.py --candidatos revisao_llm/saida/candidatos_qwen8b_test.jsonl \
        --textos ~/Downloads/Recorte_imagens/claims_extractor/patentes_xml_embeddings_ipc.csv \
        --n 100 --saida revisao_llm/saida/revisao_qwen38_27b.jsonl
"""
from __future__ import annotations
import argparse, csv, json, os, random, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from revisao_llm.ipc_db import IPC  # noqa: E402

# ----------------------------------------------------------------------------------------------- cliente da LLM


class LLM:
    """Cliente no mesmo padrão do patenteia_search (semantic_api/exame_tecnico.py, LLM do Ibict):
    POST {base}/v1/chat/completions, sem proxies do ambiente, temperatura 0,2, raciocínio desligado
    (chat_template_kwargs.enable_thinking=False), response_format json_object; em HTTP 400 repete sem
    response_format e, se houver, com o contexto reduzido (o gateway do cluster recusa payloads perto do limite)."""

    def __init__(self, url: str, modelo: str, chave: str | None, pensar: bool, temperatura: float,
                 max_tokens: int, formato_json: str, timeout: float):
        url = url.strip().rstrip("/")
        self.url = url if url.endswith("/v1") else url + "/v1"
        self.modelo, self.chave, self.pensar = modelo, chave, pensar
        self.temperatura, self.max_tokens, self.formato_json, self.timeout = \
            temperatura, max_tokens, formato_json, timeout
        # o cluster do Ibict está na rede institucional: ignora proxies do ambiente (session.trust_env = False)
        self._abrir = urllib.request.build_opener(urllib.request.ProxyHandler({})).open

    def _req(self, caminho: str, corpo: dict | None = None) -> dict:
        cab = {"Content-Type": "application/json"}
        if self.chave:
            cab["Authorization"] = f"Bearer {self.chave}"
        dados = json.dumps(corpo).encode() if corpo is not None else None
        req = urllib.request.Request(self.url + caminho, data=dados, headers=cab, method="POST" if dados else "GET")
        with self._abrir(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        return d[0] if isinstance(d, list) and d else d

    def modelos(self) -> list[str]:
        return [m["id"] for m in self._req("/models")["data"]]

    def _corpo(self, mensagens: list[dict], formato: str | None, schema: dict | None) -> dict:
        corpo = {"model": self.modelo, "messages": mensagens, "temperature": self.temperatura,
                 "max_tokens": self.max_tokens, "stream": False,
                 "chat_template_kwargs": {"enable_thinking": self.pensar}}
        if formato == "json_object":
            corpo["response_format"] = {"type": "json_object"}
        elif formato == "json_schema" and schema is not None:
            corpo["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "resposta", "schema": schema, "strict": True}}
        return corpo

    def chat(self, sistema: str, usuario: str, schema: dict | None = None, usuario_reduzido: str | None = None,
             tentativas_rede: int = 3) -> dict:
        """Tentativas como no pi-homol: (mensagens, formato JSON) -> (mensagens, sem formato) -> (reduzidas, sem)."""
        msgs = lambda u: [{"role": "system", "content": sistema}, {"role": "user", "content": u}]  # noqa: E731
        fmt = None if self.formato_json == "nenhum" else self.formato_json
        planos = [(usuario, fmt)] + ([(usuario, None)] if fmt else [])
        if usuario_reduzido is not None:
            planos.append((usuario_reduzido, None))
        ultimo = None
        for i, (u, f) in enumerate(planos):
            for t in range(tentativas_rede):
                try:
                    t0 = time.time()
                    r = self._req("/chat/completions", self._corpo(msgs(u), f, schema))
                    msg = r["choices"][0]["message"]
                    conteudo = re.sub(r"^\s*<think>.*?</think>\s*", "", msg.get("content") or "", flags=re.S)
                    return {"conteudo": conteudo,
                            "raciocinio": msg.get("reasoning_content") or msg.get("reasoning") or "",
                            "uso": r.get("usage", {}), "segundos": round(time.time() - t0, 2),
                            "fim": r["choices"][0].get("finish_reason"), "tentativa": i,
                            "formato": f, "reduzido": u is usuario_reduzido and usuario_reduzido is not None,
                            "chars_entrada": len(sistema) + len(u)}
                except urllib.error.HTTPError as e:
                    ultimo = f"HTTP {e.code}: {e.read()[:300]!r}"
                    if e.code == 400:
                        break                      # próximo plano (sem response_format / contexto reduzido)
                    if e.code in (401, 403):
                        raise RuntimeError(f"o LLM recusou o acesso ({ultimo})") from e
                    time.sleep(2 * (t + 1))
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    ultimo = f"conexão: {e} (verifique a VPN institucional)"
                    time.sleep(2 * (t + 1))
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                    ultimo = f"resposta em formato inesperado: {e}"
                    break
        raise RuntimeError(f"falha na chamada ao LLM: {ultimo}")


def extrair_json(texto: str) -> dict | None:
    """Como _parse_llm_json_response do patenteia_search: tira cercas ```json, tenta o texto inteiro e, se falhar,
    decodifica o primeiro objeto JSON encontrado."""
    t = re.sub(r"<think>.*?</think>", "", texto or "", flags=re.S).strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        i = t.find("{")
        if i < 0:
            return None
        try:
            d, _ = json.JSONDecoder().raw_decode(t[i:])
        except json.JSONDecodeError:
            return None
    return d if isinstance(d, dict) else None

# ----------------------------------------------------------------------------------------------- prompts


SISTEMA = """Você é um examinador de patentes experiente na Classificação Internacional de Patentes (IPC), versão \
2026.01. Classifique a invenção pelo que ela efetivamente reivindica (o objeto técnico das reivindicações \
independentes), não por palavras soltas. Regras da IPC a observar:
- o título de um subgrupo deve ser lido junto com os títulos dos níveis acima dele (a hierarquia de pontos);
- prefira o local mais específico que cubra a invenção como um todo; um pedido pode ter várias classificações;
- respeite as notas e remissões das subclasses e grupos (elas dizem o que fica fora de cada local).
Responda somente com o JSON pedido, sem texto fora dele."""

ETAPA1 = """## Pedido de patente
{pedido}

## Subclasses candidatas (ordem do classificador automático)
{subclasses}

## Grupos principais candidatos (ordem do classificador automático)
{grupos}

## Tarefa
Reordene TODAS as subclasses candidatas e TODOS os grupos principais candidatos, do mais adequado para o menos \
adequado a este pedido. Use apenas os códigos listados acima. Escreva SOMENTE o código (por exemplo "A61K" ou \
"A61K 31/00"), sem o título. Explique a escolha principal em até duas frases.

Formato:
{{"subclasses": ["...", "..."], "grupos": ["...", "..."], "justificativa": "..."}}"""

ETAPA2 = """## Pedido de patente
{pedido}

## Grupos principais escolhidos e seus subgrupos (IPC 2026.01; os pontos indicam o nível hierárquico)
{arvores}

## Tarefa
Indique até {k} símbolos (subgrupos, ou o próprio grupo principal se nenhum subgrupo couber), do mais adequado para \
o menos adequado, que melhor classificam este pedido. Use apenas códigos que aparecem nas árvores acima, exatamente \
como escritos, SOMENTE o código, sem o título. Para cada um, dê a confiança (0 a 1). Explique a escolha principal \
em até duas frases.

Formato:
{{"simbolos": [{{"codigo": "...", "confianca": 0.0}}, ...], "justificativa": "..."}}"""


def schema_lista(chaves: list[str], com_confianca: bool = True) -> dict:
    item = ({"type": "object", "properties": {"codigo": {"type": "string"}, "confianca": {"type": "number"}},
             "required": ["codigo", "confianca"], "additionalProperties": False}
            if com_confianca else {"type": "string"})
    props = {k: {"type": "array", "items": item} for k in chaves}
    props["justificativa"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": chaves + ["justificativa"],
            "additionalProperties": False}


def _limpar(t: str) -> str:
    t = re.sub(r"\[Imagem: [^\]]*\]", "[fórmula/tabela em imagem]", t or "")
    return re.sub(r"\s+", " ", t).strip()


def texto_pedido(r: dict, max_reiv: int) -> str:
    reiv = _limpar(r.get("reivindicacoes"))
    if len(reiv) > max_reiv:
        reiv = reiv[:max_reiv] + " [...]"
    return f"Título: {_limpar(r['titulo'])}\nResumo: {_limpar(r['resumo'])}\nReivindicações: {reiv}"


def bloco_subclasses(ipc: IPC, cods: list[str]) -> str:
    saida = []
    for c in cods:
        saida.append(ipc.descrever_subclasse(c, max_notas_chars=700) if ipc.existe(c)
                     else f"{c} — (subclasse que não existe mais na IPC 2026.01)")
    return "\n".join(saida)


def bloco_grupos(ipc: IPC, cods: list[str]) -> str:
    saida = []
    for c in cods:
        if ipc.existe(c):
            saida.append(f"{c} — {ipc.titulo(c, remissoes=True)}   [subclasse {c[:4]}: {ipc.titulo(c[:4])[:120]}]")
        else:
            saida.append(f"{c} — (grupo que não existe mais na IPC 2026.01)")
    return "\n".join(saida)


def arvore_limitada(ipc: IPC, grupo: str, pedido: dict, max_linhas: int) -> tuple[str, set[str]]:
    """Árvore completa do grupo se couber em `max_linhas`. Senão: os níveis mais altos que couberem em ~60% do limite
    (pelo menos o nível 1) + os subgrupos achados pela busca textual no título, resumo e 1ª reivindicação, com os
    seus ancestrais."""
    subs = ipc.subgrupos(grupo)
    if len(subs) + 1 <= max_linhas:
        return ipc.arvore(grupo), {grupo} | {s["codigo"] for s in subs}
    nivel = 1
    while sum(s["nivel"] <= nivel + 1 for s in subs) <= 0.6 * max_linhas and nivel < 9:
        nivel += 1
    base = {s["codigo"] for s in subs if s["nivel"] <= nivel}
    consulta = f"{pedido['titulo']} {pedido['resumo']} {_limpar(pedido.get('reivindicacoes'))[:1500]}"
    achados = [c for c, _ in ipc.buscar(consulta, grupo=grupo, limite=max_linhas)
               if c != grupo and c not in base]
    mostrar = set(base)
    for c in achados:                      # acrescenta achados (com ancestrais) até o limite de linhas
        if len(mostrar) >= max_linhas - 1:
            break
        mostrar |= set(ipc.ancestrais(c)) & {s["codigo"] for s in subs}
    txt = ipc.arvore(grupo, somente=mostrar)
    visiveis = {grupo} | {l.split("  ")[0] for l in txt.splitlines()[1:]}
    return txt + f"\n(árvore parcial: {len(visiveis) - 1} de {len(subs)} subgrupos)", visiveis


def arvore_no_orcamento(ipc: IPC, grupo: str, pedido: dict, max_linhas: int, max_chars: int) -> tuple[str, set[str]]:
    """arvore_limitada reduzindo o número de linhas até o texto caber em `max_chars`."""
    while True:
        txt, vis = arvore_limitada(ipc, grupo, pedido, max_linhas)
        if len(txt) <= max_chars or max_linhas <= 15:
            return txt, vis
        max_linhas = max(15, int(max_linhas * min(0.8, max_chars / len(txt))))


_COD = re.compile(r"[A-H]\d{2}[A-Z](?:\s*\d{1,4}\s*/\s*\d{2,6})?")


def ordenar_validos(resp: list | None, validos: list[str], completar: bool, bruto: str | None = None) -> list[str]:
    """Códigos devolvidos pelo LLM que estão entre os válidos, sem repetição. Aceita itens como "A61K 31/00",
    {"codigo": "A61K31/00"} ou "A61K — título..." (o LLM às vezes copia o título). Se `resp` for None (JSON
    inválido ou cortado por max_tokens), usa os códigos válidos na ordem em que aparecem em `bruto`.
    Se `completar`, acrescenta os que faltaram na ordem original (para que Hit@k continue definido)."""
    vset, vistos = set(validos), []
    if resp is None:
        fontes = _COD.findall(bruto or "")
    else:
        fontes = [(it.get("codigo", "") if isinstance(it, dict) else it) for it in resp]
    for f in fontes:
        m = _COD.search(str(f))
        c = IPC.normalizar(m.group(0)) if m else None
        if c in vset and c not in vistos:
            vistos.append(c)
    if completar:
        vistos += [c for c in validos if c not in vistos]
    return vistos


# ----------------------------------------------------------------------------------------------- pipeline


def revisar_pedido(llm: LLM, ipc: IPC, cand: dict, pedido: dict, a: argparse.Namespace) -> dict:
    norm = IPC.normalizar
    subs = [norm(s["codigo"]) for s in cand["subclasses"]][:a.k_subclasses]
    grps = [norm(g["codigo"]) for g in cand["grupos"]][:a.k_grupos]
    txt, txt_red = texto_pedido(pedido, a.max_reivindicacoes), texto_pedido(pedido, a.max_reivindicacoes // 3)

    # etapa 1 — subclasses e grupos
    p1 = ETAPA1.format(pedido=txt, subclasses=bloco_subclasses(ipc, subs), grupos=bloco_grupos(ipc, grps))
    if len(SISTEMA) + len(p1) > a.max_chars_entrada:          # corta reivindicações até caber
        sobra = a.max_reivindicacoes - (len(SISTEMA) + len(p1) - a.max_chars_entrada)
        p1 = ETAPA1.format(pedido=texto_pedido(pedido, max(1000, sobra)), subclasses=bloco_subclasses(ipc, subs),
                           grupos=bloco_grupos(ipc, grps))
    p1_red = ETAPA1.format(pedido=txt_red, subclasses="\n".join(f"{c} — {ipc.titulo(c) or '(não existe na 2026.01)'}"
                                                                for c in subs), grupos=bloco_grupos(ipc, grps))
    r1 = llm.chat(SISTEMA, p1, schema_lista(["subclasses", "grupos"], com_confianca=False), usuario_reduzido=p1_red)
    j1 = extrair_json(r1["conteudo"]) or {}
    if j1:
        subs_llm = ordenar_validos(j1.get("subclasses"), subs, completar=True)
        grps_llm = ordenar_validos(j1.get("grupos"), grps, completar=True)
    else:                                   # resposta cortada: aproveita a ordem em que os códigos aparecem
        c = r1["conteudo"]
        corte = c.find('"grupos"')
        subs_llm = ordenar_validos(None, subs, True, c[:corte] if corte >= 0 else c)
        grps_llm = ordenar_validos(None, grps, True, c[corte:] if corte >= 0 else "")

    # etapa 2 — subgrupos dos G primeiros grupos, dividindo entre as árvores o espaço que sobra no contexto
    escolhidos = [g for g in grps_llm if ipc.existe(g)][:a.g_etapa2]

    def montar(texto: str, orcamento: int) -> tuple[str, set[str]]:
        fixo = len(SISTEMA) + len(ETAPA2.format(pedido=texto, arvores="", k=a.k_subgrupos))
        por_grupo = max(1500, (orcamento - fixo) // max(1, len(escolhidos)))
        arvs, vis = [], set()
        for g in escolhidos:
            t, v = arvore_no_orcamento(ipc, g, pedido, a.max_linhas_arvore, por_grupo)
            arvs.append(t); vis |= v
        return ETAPA2.format(pedido=texto, arvores="\n\n".join(arvs), k=a.k_subgrupos), vis

    p2, visiveis = montar(txt, a.max_chars_entrada)
    p2_red, vis_red = montar(txt_red, a.max_chars_entrada // 2)
    r2 = llm.chat(SISTEMA, p2, schema_lista(["simbolos"]), usuario_reduzido=p2_red)
    if r2.get("reduzido"):
        visiveis = vis_red
    j2 = extrair_json(r2["conteudo"]) or {}
    simbolos = ordenar_validos(j2.get("simbolos") if j2 else None, sorted(visiveis), completar=False,
                               bruto=r2["conteudo"])[:a.k_subgrupos]

    return {
        "numero_pedido": cand["numero_pedido"], "modelo": llm.modelo, "pensar": llm.pensar,
        "candidatos": {"subclasses": subs, "grupos": grps},
        "llm": {"subclasses": subs_llm, "grupos": grps_llm, "simbolos": simbolos, "grupos_etapa2": escolhidos,
                "subgrupos_mostrados": len(visiveis) - len(escolhidos)},
        "json_ok": {"etapa1": bool(j1), "etapa2": bool(j2)},
        "justificativa": {"etapa1": j1.get("justificativa"), "etapa2": j2.get("justificativa")},
        "bruto": {"etapa1": r1, "etapa2": r2},
    }


def testar(llm: LLM) -> None:
    print("servidor:", llm.url)
    try:
        print("modelos servidos:", llm.modelos())
    except Exception as e:  # noqa: BLE001 — o gateway pode não expor /models
        print("(sem /v1/models:", e, ")")
    print("usando:", llm.modelo)
    r = llm.chat("Responda somente com JSON.", 'Devolva {"ok": true, "modelo": "<seu nome>"}.',
                 {"type": "object", "properties": {"ok": {"type": "boolean"}, "modelo": {"type": "string"}},
                  "required": ["ok", "modelo"], "additionalProperties": False})
    print(json.dumps(r, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # padrão: as mesmas variáveis do patenteia_search (semantic_api/.env); base do cluster, com ou sem /v1
    ap.add_argument("--url", default=os.environ.get("EXAME_LLM_BASE_URL") or os.environ.get("QUERY_BUILDER_LLM_BASE_URL")
                    or os.environ.get("LLM_BASE_URL") or "http://172.16.115.61:8001")
    ap.add_argument("--modelo", default=os.environ.get("EXAME_LLM_MODEL") or os.environ.get("QUERY_BUILDER_LLM_MODEL")
                    or os.environ.get("LLM_MODEL") or "ibict-llm")
    ap.add_argument("--pensar", action="store_true", help="liga o raciocínio do Qwen (o pi-homol usa desligado)")
    ap.add_argument("--temperatura", type=float, default=0.2, help="0,2 como no Exame técnico")
    ap.add_argument("--max-tokens", type=int, default=None, help="padrão: 3.000 (8.000 com --pensar)")
    ap.add_argument("--formato-json", default="json_object", choices=["json_object", "json_schema", "nenhum"],
                    help="response_format; json_object como no pi-homol")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("EXAME_LLM_TIMEOUT")
                                                          or os.environ.get("QUERY_BUILDER_LLM_TIMEOUT") or 300))
    ap.add_argument("--max-chars-entrada", type=int, default=int(os.environ.get("EXAME_INPUT_MAX_CHARS") or 20000),
                    help="limite de caracteres do prompt (o contexto do LLM do Ibict é pequeno)")
    ap.add_argument("--testar", action="store_true", help="só testa a conexão e o modelo")
    ap.add_argument("--candidatos", type=Path)
    ap.add_argument("--textos", type=Path, help="CSV da Amostra 1 (numero_pedido, titulo, resumo, reivindicacoes)")
    ap.add_argument("--ipc", type=Path, default=RAIZ / "revisao_llm/ipc_20260101.sqlite")
    ap.add_argument("--idioma-ipc", default="pt", choices=["pt", "en"])
    ap.add_argument("--n", type=int, default=100, help="pedidos sorteados (0 = todos)")
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--k-subclasses", type=int, default=5)
    ap.add_argument("--k-grupos", type=int, default=10)
    ap.add_argument("--g-etapa2", type=int, default=3, help="grupos da etapa 1 cujas árvores vão para a etapa 2")
    ap.add_argument("--k-subgrupos", type=int, default=5)
    ap.add_argument("--max-linhas-arvore", type=int, default=150)
    ap.add_argument("--max-reivindicacoes", type=int, default=int(os.environ.get("EXAME_DOC_MAX_CHARS") or 6000),
                    help="caracteres das reivindicações no prompt")
    ap.add_argument("--paralelo", type=int, default=4)
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()

    llm = LLM(a.url, a.modelo, os.environ.get("EXAME_LLM_API_KEY") or os.environ.get("LLM_API_KEY"), a.pensar,
              a.temperatura, a.max_tokens or (8000 if a.pensar else 3000), a.formato_json, a.timeout)
    if a.testar:
        testar(llm); return
    assert a.candidatos and a.textos and a.saida, "--candidatos, --textos e --saida são obrigatórios"

    cands = [json.loads(l) for l in open(a.candidatos, encoding="utf-8")]
    if a.n and a.n < len(cands):
        cands = random.Random(a.semente).sample(cands, a.n)
    csv.field_size_limit(sys.maxsize)
    precisa = {c["numero_pedido"] for c in cands}
    textos = {r["numero_pedido"].strip(): r for r in csv.DictReader(open(a.textos, encoding="utf-8-sig"))
              if r["numero_pedido"].strip() in precisa}
    faltam = precisa - textos.keys()
    assert not faltam, f"{len(faltam)} pedidos sem texto no CSV, ex.: {sorted(faltam)[:5]}"

    a.saida.parent.mkdir(parents=True, exist_ok=True)
    feitos = set()
    if a.saida.exists():
        feitos = {json.loads(l)["numero_pedido"] for l in open(a.saida, encoding="utf-8") if l.strip()}
    pendentes = [c for c in cands if c["numero_pedido"] not in feitos]
    print(f"modelo {llm.modelo} | pensar={llm.pensar} | {len(pendentes)} pendentes de {len(cands)}", flush=True)

    trava, t0, erros = Lock(), time.time(), 0

    def tarefa(c: dict) -> dict:
        return revisar_pedido(llm, IPC(a.ipc, a.idioma_ipc), c, textos[c["numero_pedido"]], a)

    with ThreadPoolExecutor(a.paralelo) as ex, open(a.saida, "a", encoding="utf-8") as out:
        futuros = {ex.submit(tarefa, c): c["numero_pedido"] for c in pendentes}
        for i, f in enumerate(as_completed(futuros), 1):
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001 — registra e segue
                erros += 1
                print(f"[erro] {futuros[f]}: {e}", flush=True)
                continue
            with trava:
                out.write(json.dumps(res, ensure_ascii=False) + "\n"); out.flush()
            if i % 10 == 0 or i == len(pendentes):
                print(f"{i}/{len(pendentes)}  {time.time() - t0:.0f}s  erros={erros}", flush=True)


if __name__ == "__main__":
    main()
