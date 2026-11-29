"""Etapas 1 e 2 — revisão dos candidatos do preditor por uma LLM com acesso à IPC (servidor compatível com a API
da OpenAI, p. ex. vLLM ou SGLang).

Etapa 1: a LLM lê o pedido (título, resumo, reivindicações) e os candidatos do preditor, com títulos e notas da IPC
         2026.01, e reordena as subclasses e os grupos principais. Só pode escolher entre os candidatos.
Etapa 2: para os G primeiros grupos da etapa 1, a LLM recebe a árvore de subgrupos (hierarquia em pontos) e recomenda
         até 5 subgrupos. Códigos que não estão na árvore mostrada são descartados.

Cada pedido vira uma linha no JSONL de saída (respostas brutas, tokens e tempo incluídos); rodar de novo continua de
onde parou.

Teste do servidor (lista os modelos servidos e faz uma chamada mínima):
    python revisao_llm/revisar.py --testar        # padrão: LLM do Ibict (ibict-llm, 172.16.115.61:8001, VPN)
    # outro servidor: LLM_URL=http://.../v1  LLM_MODELO=...  LLM_API_KEY=...  (a chave é opcional)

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
    def __init__(self, url: str, modelo: str | None, chave: str | None, pensar: bool, temperatura: float,
                 max_tokens: int, schema: bool, timeout: int = 600):
        self.url, self.chave = url.rstrip("/"), chave
        self.modelo = modelo or self.modelos()[0]
        self.pensar, self.temperatura, self.max_tokens, self.schema, self.timeout = \
            pensar, temperatura, max_tokens, schema, timeout

    def _req(self, caminho: str, corpo: dict | None = None) -> dict:
        cab = {"Content-Type": "application/json"}
        if self.chave:
            cab["Authorization"] = f"Bearer {self.chave}"
        dados = json.dumps(corpo).encode() if corpo is not None else None
        req = urllib.request.Request(self.url + caminho, data=dados, headers=cab, method="POST" if dados else "GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def modelos(self) -> list[str]:
        return [m["id"] for m in self._req("/models")["data"]]

    def chat(self, sistema: str, usuario: str, schema: dict | None = None, tentativas: int = 3) -> dict:
        corpo = {
            "model": self.modelo, "temperature": self.temperatura, "top_p": 0.95 if self.pensar else 0.8,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
            # Qwen3: liga/desliga o raciocínio pelo template (vLLM e SGLang aceitam chat_template_kwargs)
            "chat_template_kwargs": {"enable_thinking": self.pensar},
        }
        if schema is not None and self.schema:
            corpo["response_format"] = {"type": "json_schema",
                                        "json_schema": {"name": "resposta", "schema": schema, "strict": True}}
        erro = None
        for t in range(tentativas):
            try:
                t0 = time.time()
                r = self._req("/chat/completions", corpo)
                msg = r["choices"][0]["message"]
                return {"conteudo": msg.get("content") or "",
                        "raciocinio": msg.get("reasoning_content") or msg.get("reasoning") or "",
                        "uso": r.get("usage", {}), "segundos": round(time.time() - t0, 2),
                        "fim": r["choices"][0].get("finish_reason")}
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                erro = e
                if isinstance(e, urllib.error.HTTPError):
                    erro = f"HTTP {e.code}: {e.read()[:500]!r}"
                time.sleep(2 * (t + 1))
        raise RuntimeError(f"falha na chamada à LLM: {erro}")


def extrair_json(texto: str) -> dict | None:
    """JSON da resposta: aceita blocos ```json, texto antes/depois e o <think> que sobrar no conteúdo."""
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", texto, re.S)
    cand = m.group(1) if m else texto[texto.find("{"): texto.rfind("}") + 1]
    try:
        return json.loads(cand)
    except json.JSONDecodeError:
        return None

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
Reordene TODAS as subclasses candidatas e TODOS os grupos principais candidatos, da mais adequada para a menos \
adequada a este pedido. Use apenas os códigos listados acima, exatamente como escritos. Para cada código, dê a \
confiança (0 a 1) de que ele é uma classificação correta do pedido. Explique a escolha principal em até duas frases.

Formato:
{{"subclasses": [{{"codigo": "...", "confianca": 0.0}}, ...],
 "grupos": [{{"codigo": "...", "confianca": 0.0}}, ...],
 "justificativa": "..."}}"""

ETAPA2 = """## Pedido de patente
{pedido}

## Grupos principais escolhidos e seus subgrupos (IPC 2026.01; os pontos indicam o nível hierárquico)
{arvores}

## Tarefa
Indique até {k} símbolos (subgrupos, ou o próprio grupo principal se nenhum subgrupo couber), do mais adequado para \
o menos adequado, que melhor classificam este pedido. Use apenas códigos que aparecem nas árvores acima, exatamente \
como escritos. Para cada um, dê a confiança (0 a 1). Explique a escolha principal em até duas frases.

Formato:
{{"simbolos": [{{"codigo": "...", "confianca": 0.0}}, ...], "justificativa": "..."}}"""


def schema_lista(chaves: list[str]) -> dict:
    item = {"type": "object", "properties": {"codigo": {"type": "string"}, "confianca": {"type": "number"}},
            "required": ["codigo", "confianca"], "additionalProperties": False}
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


def ordenar_validos(resp: list | None, validos: list[str], completar: bool) -> list[str]:
    """Códigos devolvidos pela LLM que estão entre os válidos, sem repetição; se `completar`, acrescenta os que
    faltaram na ordem original (para que Hit@k continue definido)."""
    norm = IPC.normalizar
    vset, vistos = set(validos), []
    for it in resp or []:
        c = norm(str(it.get("codigo", ""))) if isinstance(it, dict) else norm(str(it))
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
    txt = texto_pedido(pedido, a.max_reivindicacoes)

    r1 = llm.chat(SISTEMA, ETAPA1.format(pedido=txt, subclasses=bloco_subclasses(ipc, subs),
                                         grupos=bloco_grupos(ipc, grps)),
                  schema_lista(["subclasses", "grupos"]))
    j1 = extrair_json(r1["conteudo"]) or {}
    subs_llm = ordenar_validos(j1.get("subclasses"), subs, completar=True)
    grps_llm = ordenar_validos(j1.get("grupos"), grps, completar=True)

    escolhidos = [g for g in grps_llm if ipc.existe(g)][:a.g_etapa2]
    arvores, visiveis = [], set()
    for g in escolhidos:
        t, v = arvore_limitada(ipc, g, pedido, a.max_linhas_arvore)
        arvores.append(t); visiveis |= v
    r2 = llm.chat(SISTEMA, ETAPA2.format(pedido=txt, arvores="\n\n".join(arvores), k=a.k_subgrupos),
                  schema_lista(["simbolos"]))
    j2 = extrair_json(r2["conteudo"]) or {}
    simbolos = ordenar_validos(j2.get("simbolos"), sorted(visiveis), completar=False)[:a.k_subgrupos]

    return {
        "numero_pedido": cand["numero_pedido"], "modelo": llm.modelo, "pensar": llm.pensar,
        "candidatos": {"subclasses": subs, "grupos": grps},
        "llm": {"subclasses": subs_llm, "grupos": grps_llm, "simbolos": simbolos, "grupos_etapa2": escolhidos},
        "json_ok": {"etapa1": bool(j1), "etapa2": bool(j2)},
        "justificativa": {"etapa1": j1.get("justificativa"), "etapa2": j2.get("justificativa")},
        "bruto": {"etapa1": r1, "etapa2": r2},
    }


def testar(llm: LLM) -> None:
    print("modelos servidos:", llm.modelos())
    print("usando:", llm.modelo)
    r = llm.chat("Responda somente com JSON.", 'Devolva {"ok": true, "modelo": "<seu nome>"}.',
                 {"type": "object", "properties": {"ok": {"type": "boolean"}, "modelo": {"type": "string"}},
                  "required": ["ok", "modelo"], "additionalProperties": False})
    print(json.dumps(r, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # padrão: o LLM do Ibict usado pelo patenteia_search (pi-homol), acessível pela VPN
    ap.add_argument("--url", default=os.environ.get("LLM_URL", "http://172.16.115.61:8001/v1"))
    ap.add_argument("--modelo", default=os.environ.get("LLM_MODELO", "ibict-llm"))
    ap.add_argument("--pensar", action="store_true", help="liga o modo de raciocínio do Qwen3 (mais lento)")
    ap.add_argument("--temperatura", type=float, default=None, help="padrão: 0,6 com --pensar, 0,7 sem")
    ap.add_argument("--max-tokens", type=int, default=None, help="padrão: 16.384 com --pensar, 2.048 sem")
    ap.add_argument("--sem-schema", action="store_true", help="não pede saída estruturada (json_schema)")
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
    ap.add_argument("--max-reivindicacoes", type=int, default=8000, help="caracteres das reivindicações no prompt")
    ap.add_argument("--paralelo", type=int, default=4)
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()

    llm = LLM(a.url, a.modelo, os.environ.get("LLM_API_KEY"), a.pensar,
              a.temperatura if a.temperatura is not None else (0.6 if a.pensar else 0.7),
              a.max_tokens or (16384 if a.pensar else 2048), not a.sem_schema)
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
