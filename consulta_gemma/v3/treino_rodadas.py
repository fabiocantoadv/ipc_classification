#!/usr/bin/env python3
"""Rodadas do classificador IPC (TAC = média TA + C) com as Amostras 1 + 2 + amostras novas, para qualquer modelo de
embeddings (EmbeddingGemma 2 de produção, Qwen3-Embedding 4B…).

Mesma receita do modelo em produção no pi-homol (consulta_gemma/export_v2.py): logística um-contra-todos com Adam
(lr 0,02, lotes de 1.024, 30 épocas, λ = 0, mesma semente), vetores TAC = média normalizada de TA e Claims,
universo fixo da Amostra 1 (2.585 grupos principais, 575 subclasses), decodificação hierárquica
(nota do grupo = log σ(grupo) + log σ(subclasse-mãe)).

Treinos (um modelo de grupo e um de subclasse cada), cumulativos:
  v1v2        Amostra 1 + Amostra 2   -> reprodução da 2ª rodada (conferência: teste da Amostra 1 ≈ produção)
  v1v2v3      + Amostra 3 (--extra v3:...)  -> 3ª rodada
  v1v2v3a4    + Amostra 4 (--extra a4:...)  -> 4ª rodada
Amostras novas: dataset_ipc_<prefixo> (Amostra 3 = RPIs de abr–dez/2025; Amostra 4 = RPIs de 2024), sem os pedidos
da prova e das amostras anteriores; os IPC antigos são levados à 2026.01 pela mesma concordância da Amostra 2 (só 1:1)
e ficam só os rótulos do universo. A última rodada é comparada com a produção e com a rodada anterior.

Avaliação: validação e teste da Amostra 1 (árbitro de todas as rodadas), teste da Amostra 3, e comparação pareada
(bootstrap) com o modelo em produção e com a reprodução v1v2. Exporta os .npz da 3ª rodada no formato do
semantic_api/ipc_models do pi-homol (limiar e top_n escolhidos na validação da Amostra 1, como no export_v2).

Gemma 2 (exporta no formato da API do pi-homol):
    python consulta_gemma/v3/treino_rodadas.py --nome gemma2 \
        --ta1 vetores_gemma2/TA --c1 vetores_gemma2/Claims --ta2 v2_gemma2_ta.npy --c2 v2_gemma2_claims.npy \
        --extra v3:v3_gemma2:dataset_ipc_v3.csv --extra a4:a4_gemma2:dataset_ipc_a4.csv \
        --producao ~/Downloads/patenteia_search_ref/semantic_api/ipc_models
Qwen3-Embedding 4B (pastas de blocos do embeddings_qwen3.ipynb; exporta no formato do repositório, grupo_W…):
    python consulta_gemma/v3/treino_rodadas.py --nome qwen4b \
        --ta1 qwen4b_a1/4B_TA --c1 qwen4b_a1/4B_C --ta2 qwen4b_a2/4B_TA --c2 qwen4b_a2/4B_C \
        --extra v3:v3/4B/TA,v3/4B/C:dataset_ipc_v3.csv --extra a4:a4/4B/TA,a4/4B/C:dataset_ipc_a4.csv \
        --referencia consulta_gemma/qwen8b/modelos/modelo_qwen4b_media_v1v2.npz
Só precisa de numpy (usa torch na GPU para o treino, se houver; mesma receita).
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, sys, time
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from consulta_gemma.qwen8b.comum import bootstrap_pareado, rotulos_amostra2  # noqa: E402
from revisao_llm.candidatos import ler_vetores  # noqa: E402  (lê blocos embeddings*/pedidos* ou ids*)

QWEN = RAIZ / "consulta_gemma/qwen8b"
CONC = RAIZ / "consulta_gemma/v2/concordancia_ipc_grupos.json"
EPOCAS, LAM, LOTE, LR, SEMENTE = 30, 0.0, 1024, 0.02, 0
RARO = 10
GEMMA_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"


# ------------------------------------------------------------------------------------------------ receita
def treinar(X, Y):
    """hierarquia_piloto.train_flat: logística OvR com Adam (receita da produção). Na GPU, a mesma conta em PyTorch
    (mesma inicialização, mesmos lotes pela mesma semente — como o classificador_ipc_qwen8b.ipynb)."""
    try:
        import torch
        if torch.cuda.is_available():
            return treinar_torch(X, Y, torch)
    except ImportError:
        pass
    Y = Y.astype(np.float32); K, dim = Y.shape[1], X.shape[1]
    W = np.zeros((K, dim), np.float32)
    prior = Y.mean(0).clip(1e-4, 1 - 1e-4); c = np.log(prior / (1 - prior)).astype(np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mc = np.zeros_like(c); vc = np.zeros_like(c)
    rng = np.random.default_rng(SEMENTE); n = len(X); t = 0
    for _ in range(EPOCAS):
        for idx in np.array_split(rng.permutation(n), max(1, n // LOTE)):
            t += 1
            z = X[idx] @ W.T + c
            err = (1 / (1 + np.exp(-z)) - Y[idx]) / len(idx)
            for p_, g_, m_, v_ in ((W, err.T @ X[idx] + LAM * W, mW, vW), (c, err.sum(0), mc, vc)):
                m_ *= 0.9; m_ += 0.1 * g_; v_ *= 0.999; v_ += 0.001 * g_ * g_
                p_ -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    return W, c


def treinar_torch(X, Y, torch):
    d = "cuda"
    X = torch.as_tensor(np.ascontiguousarray(X, np.float32), device=d); Y = torch.as_tensor(Y, dtype=torch.float32, device=d)
    K, dim = Y.shape[1], X.shape[1]
    W = torch.zeros((K, dim), device=d)
    prior = Y.mean(0).clamp(1e-4, 1 - 1e-4); c = torch.log(prior / (1 - prior))
    mW, vW, mc, vc = torch.zeros_like(W), torch.zeros_like(W), torch.zeros_like(c), torch.zeros_like(c)
    rng = np.random.default_rng(SEMENTE); n = len(X); t = 0
    for _ in range(EPOCAS):
        for idx in np.array_split(rng.permutation(n), max(1, n // LOTE)):
            t += 1
            ii = torch.as_tensor(idx, device=d); xb = X[ii]
            err = (torch.sigmoid(xb @ W.T + c) - Y[ii]) / len(idx)
            for p_, g_, m_, v_ in ((W, err.T @ xb + LAM * W, mW, vW), (c, err.sum(0), mc, vc)):
                m_.mul_(0.9).add_(0.1 * g_); v_.mul_(0.999).add_(0.001 * g_ * g_)
                p_.sub_(LR * (m_ / (1 - 0.9 ** t)) / (torch.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8))
    return W.cpu().numpy(), c.cpu().numpy()


def log_sig(z):
    return -np.logaddexp(0.0, -z)


def tac(ta, c):
    x = (ta.astype(np.float32) + c.astype(np.float32)) / 2
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ------------------------------------------------------------------------------------------------ dados
def amostra1(ta, c):
    U = json.load(open(QWEN / "poc1_universo.json", encoding="utf-8"))
    G, S = U["grupos"], U["subclasses"]
    gpos = {x: i for i, x in enumerate(G)}; spos = {x: i for i, x in enumerate(S)}
    linhas = list(csv.DictReader(gzip.open(QWEN / "poc1_rotulos.csv.gz", "rt", encoding="utf-8")))
    ids = [r["numero_pedido"] for r in linhas]
    YG = np.zeros((len(linhas), len(G)), bool); YS = np.zeros((len(linhas), len(S)), bool)
    total = np.zeros(len(linhas), np.int32)                       # grupos verdadeiros (inclusive fora do universo)
    for i, r in enumerate(linhas):
        cods = {x.strip().replace(" ", "") for x in r["ipc"].split(";") if x.strip()}
        gs = {x.split("/")[0] + "/00" for x in cods}; ss = {x[:4] for x in cods}
        total[i] = len(gs)
        for x in gs & gpos.keys(): YG[i, gpos[x]] = True
        for x in ss & spos.keys(): YS[i, spos[x]] = True
    parte = np.array([r["split"] for r in linhas])
    idx = {p: np.where(parte == p)[0] for p in ("train", "validation", "test")}
    assert {p: len(v) for p, v in idx.items()} == {"train": 13565, "validation": 2928, "test": 2918}
    VT, it = ler_vetores(ta); VC, ic = ler_vetores(c)
    pt = {n: i for i, n in enumerate(it)}; pc = {n: i for i, n in enumerate(ic)}
    faltam = [n for n in ids if n not in pt or n not in pc]
    assert not faltam, f"{len(faltam)} pedidos da Amostra 1 sem vetor, ex.: {faltam[:5]}"
    X = tac(VT[[pt[n] for n in ids]], VC[[pc[n] for n in ids]])
    return dict(G=G, S=S, gpos=gpos, spos=spos, ids=ids, YG=YG, YS=YS, total=total, idx=idx, X=X,
                PAI=np.array([spos[g[:4]] for g in G]))


def vetores_alinhados(caminho, ids, tirar_zeros=False):
    """Vetores de um .npy (já na ordem de `ids`) ou de uma pasta de blocos (embeddings*/pedidos* ou ids*), alinhados a `ids`."""
    caminho = Path(caminho)
    if caminho.is_file():
        V = np.load(caminho); assert len(V) == len(ids), (caminho, len(V), len(ids)); return V
    V, lidos = ler_vetores(caminho)
    chave = (lambda x: x.lstrip("0")) if tirar_zeros else (lambda x: x)
    pos = {chave(n): i for i, n in enumerate(lidos)}
    faltam = [n for n in ids if chave(n) not in pos]
    assert not faltam, f"{len(faltam)} pedidos sem vetor em {caminho}, ex.: {faltam[:5]}"
    return V[[pos[chave(n)] for n in ids]]


def amostra2(ta, c):
    r = rotulos_amostra2(QWEN)
    ids = r["numero_base"]
    return r, tac(vetores_alinhados(ta, ids, True), vetores_alinhados(c, ids, True))


_CONC = None


def atualizar_grupo(g, sub):
    """train_v2.atualizar_grupo: concordância da IPC até a 2026.01 (1:1 -> grupo novo; 1:N -> só a subclasse, se única)."""
    global _CONC
    if _CONC is None:
        _CONC = json.loads(CONC.read_text(encoding="utf-8"))
    cur = {g}
    for v in sorted(_CONC):
        nxt = set()
        for x in cur:
            nxt |= set(_CONC[v].get(x, [x]))
        cur = nxt
    if cur == {g}:
        return g, sub
    subs = {x[:4] for x in cur}
    return (next(iter(cur)) if len(cur) == 1 else None), (next(iter(subs)) if len(subs) == 1 else None)


def amostra_nova(prefixo, vetores, dataset, A1):
    """`vetores`: pasta do notebook da H200 do Gemma (<prefixo>_gemma2_ta.npy, <prefixo>_ids.csv) ou
    "pasta_TA,pasta_C" com blocos do embeddings_qwen3.ipynb."""
    abrir = gzip.open if str(dataset).endswith(".gz") else open
    csv.field_size_limit(sys.maxsize)
    linhas = list(csv.DictReader(abrir(dataset, "rt", encoding="utf-8")))
    ids_ds = [r["numero_base"] for r in linhas]
    if "," in vetores:
        p_ta, p_c = vetores.split(",", 1)
        X = tac(vetores_alinhados(p_ta, ids_ds), vetores_alinhados(p_c, ids_ds))
        ids = ids_ds
    else:
        pasta = Path(vetores)
        ids = [r["numero_base"] for r in csv.DictReader(open(pasta / f"{prefixo}_ids.csv", encoding="utf-8"))]
        assert ids_ds == ids, f"ordem do dataset {prefixo} diferente da dos vetores"
        X = tac(np.load(pasta / f"{prefixo}_gemma2_ta.npy"), np.load(pasta / f"{prefixo}_gemma2_claims.npy"))
    YG = np.zeros((len(linhas), len(A1["G"])), bool); YS = np.zeros((len(linhas), len(A1["S"])), bool)
    for i, r in enumerate(linhas):
        for c in r["ipc"].split(";"):
            c = c.strip().replace(" ", "")
            if not c:
                continue
            g, sub = atualizar_grupo(c.split("/")[0] + "/00", c[:4])
            if g in A1["gpos"]: YG[i, A1["gpos"][g]] = True
            if sub in A1["spos"]: YS[i, A1["spos"][sub]] = True
    parte = np.array([r["split"] for r in linhas])
    return dict(X=X, YG=YG, YS=YS, parte=parte, ids=ids)


# ------------------------------------------------------------------------------------------------ avaliação
def decodificar(X, Wg, bg, Ws, bs, PAI, nS):
    nota = log_sig(X @ Wg.T + bg) + log_sig(X @ Ws.T + bs)[:, PAI]
    melhor = np.full((len(X), nS), -np.inf)
    for k in range(nS):
        f = np.where(PAI == k)[0]
        if len(f):
            melhor[:, k] = nota[:, f].max(1)
    return np.argsort(-nota, 1)[:, :5], np.argsort(-melhor, 1)[:, :3]


def metricas(og, os_, yg, ys, suporte):
    h = np.take_along_axis(yg, og, 1); hs = np.take_along_axis(ys, os_, 1)
    r = {f"grupo@{k}": float(h[:, :k].any(1).mean()) for k in (1, 3, 5)}
    r.update({f"subclasse@{k}": float(hs[:, :k].any(1).mean()) for k in (1, 3)})
    em5 = np.zeros_like(yg); np.put_along_axis(em5, og, True, 1)
    for nome, m in (("raros", suporte < RARO), ("frequentes", suporte >= RARO)):
        r[f"recall@5_{nome}"] = float((yg[:, m] & em5[:, m]).sum() / max(1, yg[:, m].sum()))
    r["n"] = int(len(yg))
    pp = np.stack([h[:, 0], h[:, :3].any(1), hs[:, 0], hs.any(1)], 1).astype(int)
    return r, pp


# ------------------------------------------------------------------------------------------------ exportação
def limiar(scores, truth):
    """baseline.select_threshold (micro-F1 com pelo menos o maior escore), sem scikit-learn."""
    melhor_t, melhor_f1 = None, -1.0
    for t in np.unique(np.quantile(scores, np.linspace(0.92, 0.9995, 70))):
        pred = scores >= t
        vazio = ~pred.any(1); pred[vazio, scores[vazio].argmax(1)] = True
        tp = int((pred & truth).sum()); f1 = 2 * tp / max(1, int(pred.sum()) + int(truth.sum()))
        if f1 > melhor_f1:
            melhor_t, melhor_f1 = float(t), f1
    return melhor_t, melhor_f1


def f1_top_n(scores, truth, total_true, t, n):
    """train_query_classifier.f1_top_n."""
    order = np.argsort(-scores, axis=1)[:, :n]
    keep = np.take_along_axis(scores, order, 1) >= t; keep[:, 0] = True
    pred = np.zeros_like(truth); np.put_along_axis(pred, order, keep, 1)
    return 2 * int((pred & truth).sum()) / max(1, int(pred.sum()) + int(total_true.sum()))


def hit(scores, y, k):
    top = np.argsort(-scores, axis=1)[:, :k]
    return float(np.take_along_axis(y, top, 1).any(1).mean())


def exportar(pasta, W, b, classes, nivel, A1, y, total, meta_extra):
    val = A1["X"][A1["idx"]["validation"]] @ W.T + b
    yv = y[A1["idx"]["validation"]]
    t, f1 = limiar(val, yv)
    tv = total if nivel == "main_group" else yv.sum(1)
    por_n = {n: f1_top_n(val, yv, tv, t, n) for n in range(1, 6)}
    top_n = max(por_n, key=lambda n: (round(por_n[n], 6), -n))
    te = A1["X"][A1["idx"]["test"]] @ W.T + b; yt = y[A1["idx"]["test"]]
    m = {"limiar": t, "top_n": top_n, "validacao_micro_f1": f1, "validacao_hit@1": hit(val, yv, 1),
         "validacao_hit@3": hit(val, yv, 3), "teste_hit@1": hit(te, yt, 1), "teste_hit@3": hit(te, yt, 3),
         "teste_hit@5": hit(te, yt, 5)}
    meta = {"scope": "tr_r", "level": nivel, "receita": f"logística OvR, Adam, {EPOCAS} épocas, λ={LAM}",
            "vetores": "média TA + Claims", "split_seed": 42, "suporte_minimo": 2 if nivel == "main_group" else 1,
            **meta_extra, **{k: v for k, v in m.items() if k != "limiar"}}
    sha = hashlib.sha256(W.tobytes() + b.tobytes() + "\n".join(classes).encode()).hexdigest()
    caminho = Path(pasta) / f"ipc_gemma2_tr_r_{nivel}.npz"
    np.savez_compressed(
        caminho, coef=W.astype(np.float32), intercept=b.astype(np.float32), classes=np.array(classes),
        threshold=np.float32(t), top_n=np.int32(top_n), scope=np.array("tr_r"), dimension=np.int32(W.shape[1]),
        normalization=np.array("unit"), level=np.array(nivel), alpha=np.float64(LAM),
        gemma_model=np.array("google/embeddinggemma-2"), gemma_revision=np.array(GEMMA_REVISION),
        prompt_name=np.array("documento: title: {title} | text: {text}"), weights_sha256=np.array(sha),
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)))
    m["weights_sha256"] = sha
    return m


# ------------------------------------------------------------------------------------------------ principal
def main(a):
    t0 = time.time(); saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)
    A1 = amostra1(a.ta1, a.c1)
    r2, X2 = amostra2(a.ta2, a.c2)
    novas = []
    for e in a.extra:
        prefixo, pasta, dataset = e.split(":", 2)
        A = amostra_nova(prefixo, pasta, dataset, A1)
        A["prefixo"] = prefixo
        A["mg"] = (A["parte"] == "train") & A["YG"].any(1); A["ms"] = (A["parte"] == "train") & A["YS"].any(1)
        novas.append(A)
    tr1 = A1["idx"]["train"]
    print("treino grupo: A1 %d + A2 %d" % (len(tr1), r2["treino_grupo"].sum()) +
          "".join(f" + {A['prefixo']} {int(A['mg'].sum())}" for A in novas), flush=True)

    # conjuntos cumulativos: v1v2, v1v2+1ª nova, v1v2+1ª+2ª ...
    base_g = ([A1["X"][tr1], X2[r2["treino_grupo"]]], [A1["YG"][tr1], r2["Yg2"][r2["treino_grupo"]]])
    base_s = ([A1["X"][tr1], X2[r2["treino_sub"]]], [A1["YS"][tr1], r2["Ys2"][r2["treino_sub"]]])
    conjuntos, nome = {"v1v2": (base_g, base_s)}, "v1v2"
    for A in novas:
        nome += A["prefixo"]
        base_g = (base_g[0] + [A["X"][A["mg"]]], base_g[1] + [A["YG"][A["mg"]]])
        base_s = (base_s[0] + [A["X"][A["ms"]]], base_s[1] + [A["YS"][A["ms"]]])
        conjuntos[nome] = (base_g, base_s)
    ultimo = nome
    modelos, sup = {}, {}
    for nome, ((xg, yg), (xs, ys)) in conjuntos.items():
        Yg = np.vstack(yg); sup[nome] = Yg.sum(0)
        arq = saida / f"modelo_{a.nome}_{nome}.npz"
        if arq.exists():
            d = np.load(arq); modelos[nome] = (d["gW"], d["gb"], d["sW"], d["sb"]); print("já treinado:", arq.name); continue
        parcial = saida / f"modelo_{a.nome}_{nome}_grupo.npz"      # cada nível é salvo ao terminar (retomada)
        if parcial.exists():
            d = np.load(parcial); Wg, bg = d["W"], d["b"]; print(f"[{nome}] grupo: já treinado", flush=True)
        else:
            Xg = np.vstack(xg); Wg, bg = treinar(Xg, Yg); np.savez(parcial, W=Wg, b=bg)
            print(f"[{nome}] grupo: {len(Xg)} pedidos ({time.time() - t0:.0f}s)", flush=True); del Xg
        Xs, Ys = np.vstack(xs), np.vstack(ys); Ws, bs = treinar(Xs, Ys)
        print(f"[{nome}] subclasse: {len(Xs)} pedidos ({time.time() - t0:.0f}s)", flush=True); del Xs, Ys
        np.savez_compressed(arq, gW=Wg, gb=bg, sW=Ws, sb=bs)
        modelos[nome] = (Wg, bg, Ws, bs)

    if a.producao:
        g = np.load(Path(a.producao).expanduser() / "ipc_gemma2_tr_r_main_group.npz")
        s = np.load(Path(a.producao).expanduser() / "ipc_gemma2_tr_r_subclass.npz")
        assert list(g["classes"]) == A1["G"] and list(s["classes"]) == A1["S"]
        modelos["producao"] = (g["coef"], g["intercept"], s["coef"], s["intercept"]); sup["producao"] = sup["v1v2"]
    if a.referencia:
        z = np.load(Path(a.referencia).expanduser(), allow_pickle=True)
        assert [str(x) for x in z["grupos"]] == A1["G"] and [str(x) for x in z["subclasses"]] == A1["S"]
        modelos["referencia"] = (z["grupo_W"], z["grupo_b"], z["subclasse_W"], z["subclasse_b"]); sup["referencia"] = sup["v1v2"]

    partes = {"A1_validacao": (A1["X"][A1["idx"]["validation"]], A1["YG"][A1["idx"]["validation"]], A1["YS"][A1["idx"]["validation"]]),
              "A1_teste": (A1["X"][A1["idx"]["test"]], A1["YG"][A1["idx"]["test"]], A1["YS"][A1["idx"]["test"]])}
    for A in novas:
        t = (A["parte"] == "test") & A["YG"].any(1)
        partes[f"{A['prefixo']}_teste"] = (A["X"][t], A["YG"][t], A["YS"][t])
    res, pp = {"receita": f"logística OvR, Adam, {EPOCAS} épocas, λ={LAM}, TAC", "modelo": a.nome, "metricas": {}}, {}
    for nome, (Wg, bg, Ws, bs) in modelos.items():
        res["metricas"][nome] = {}
        for parte, (X, yg, ys) in partes.items():
            og, os_ = decodificar(X, Wg, bg, Ws, bs, A1["PAI"], len(A1["S"]))
            r, p = metricas(og, os_, yg, ys, sup[nome]); res["metricas"][nome][parte] = r; pp[(nome, parte)] = p
    print("\n" + f"{'modelo':12s} {'parte':13s} {'grupo@1':>8s} {'grupo@3':>8s} {'grupo@5':>8s} {'sub@1':>7s} {'sub@3':>7s} {'rec@5 raros':>12s}")
    for nome in modelos:
        for parte in partes:
            r = res["metricas"][nome][parte]
            print(f"{nome:12s} {parte:13s} {r['grupo@1']:8.3f} {r['grupo@3']:8.3f} {r['grupo@5']:8.3f} "
                  f"{r['subclasse@1']:7.3f} {r['subclasse@3']:7.3f} {r['recall@5_raros']:12.3f}")
    res["comparacoes"] = {}
    nomes = list(conjuntos)
    bases = [b for b in ("producao", "referencia") if b in modelos] + ([nomes[-2]] if len(nomes) > 2 else [])
    print(f"\nDiferença pareada de {ultimo} (p.p., IC 95%):")
    for base in bases:
        for parte in [p for p in partes if p != "A1_validacao"]:
            c = {}
            for j, col in enumerate(["grupo@1", "grupo@3", "subclasse@1", "subclasse@3"]):
                d, lo, hi = bootstrap_pareado(pp[(ultimo, parte)][:, j], pp[(base, parte)][:, j]); c[col] = [d, lo, hi]
            res["comparacoes"][f"{ultimo} − {base} ({parte})"] = c
            print(f"  − {base:9s} {parte:9s} " + " | ".join(f"{k} {v[0]*100:+.1f} [{v[1]*100:+.1f}; {v[2]*100:+.1f}]" for k, v in c.items()))

    rodada = 2 + len(novas)
    Wg, bg, Ws, bs = modelos[ultimo]
    if a.nome == "gemma2":   # formato da API do pi-homol
        pasta_api = saida / f"ipc_models_rodada{rodada}"; pasta_api.mkdir(exist_ok=True)
        extra = {"treino": f"v1 ({len(tr1)} pedidos de 2026) + v2 ({int(r2['treino_grupo'].sum())})" +
                           "".join(f" + {A['prefixo']} ({int(A['mg'].sum())})" for A in novas), "rodada": rodada}
        res["exportacao"] = {
            "main_group": exportar(pasta_api, Wg, bg, A1["G"], "main_group", A1, A1["YG"], A1["total"][A1["idx"]["validation"]], extra),
            "subclass": exportar(pasta_api, Ws, bs, A1["S"], "subclass", A1, A1["YS"], None, extra)}
        for k, v in res["exportacao"].items():
            print(f"[exportado {k}] limiar {v['limiar']:.3f} top_n {v['top_n']} | teste (só o nível) Hit@1 {v['teste_hit@1']:.3f}")
        destino = pasta_api
    else:                    # formato do repositório (como consulta_gemma/qwen8b/modelos)
        destino = saida / f"modelo_{a.nome}_media_{ultimo}.npz"
        np.savez_compressed(destino, grupo_W=Wg, grupo_b=bg, subclasse_W=Ws, subclasse_b=bs,
                            grupos=np.array(A1["G"]), subclasses=np.array(A1["S"]))
    json.dump(res, open(saida / f"resultados_rodada{rodada}_{a.nome}.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n-> {saida}/resultados_rodada{rodada}_{a.nome}.json e {destino} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ta1", type=Path, required=True); p.add_argument("--c1", type=Path, required=True)
    p.add_argument("--ta2", type=Path, required=True); p.add_argument("--c2", type=Path, required=True)
    p.add_argument("--extra", action="append", default=[],
                   help="prefixo:vetores:dataset, vetores = pasta Gemma ou pasta_TA,pasta_C (repetível, em ordem)")
    p.add_argument("--nome", default="gemma2", help="rótulo do modelo de embeddings (gemma2 exporta no formato da API)")
    p.add_argument("--producao", type=Path, help="semantic_api/ipc_models do pi-homol, para a comparação")
    p.add_argument("--referencia", type=Path, help="pesos v1+v2 no formato do repositório (grupo_W…), para a comparação")
    p.add_argument("--saida", type=Path, default=RAIZ / "consulta_gemma/v3/saida")
    main(p.parse_args())
