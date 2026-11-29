#!/usr/bin/env python3
"""3ª rodada do classificador IPC de produção (EmbeddingGemma 2, TAC): treino com as Amostras 1 + 2 + 3.

Mesma receita do modelo em produção no pi-homol (consulta_gemma/export_v2.py): logística um-contra-todos com Adam
(lr 0,02, lotes de 1.024, 30 épocas, λ = 0, mesma semente), vetores TAC = média normalizada de TA e Claims,
universo fixo da Amostra 1 (2.585 grupos principais, 575 subclasses), decodificação hierárquica
(nota do grupo = log σ(grupo) + log σ(subclasse-mãe)).

Treinos (um modelo de grupo e um de subclasse cada):
  v1v2    Amostra 1 + Amostra 2   -> reprodução da 2ª rodada (conferência: teste da Amostra 1 ≈ produção)
  v1v2v3  Amostra 1 + 2 + 3       -> 3ª rodada
Amostra 3 = dataset_ipc_v3 (RPIs de abr–dez/2025, sem os pedidos da prova, das Amostras 1 e 2); os IPC antigos são
levados à 2026.01 pela mesma concordância da Amostra 2 (só 1:1) e ficam só os rótulos do universo.

Avaliação: validação e teste da Amostra 1 (árbitro de todas as rodadas), teste da Amostra 3, e comparação pareada
(bootstrap) com o modelo em produção e com a reprodução v1v2. Exporta os .npz da 3ª rodada no formato do
semantic_api/ipc_models do pi-homol (limiar e top_n escolhidos na validação da Amostra 1, como no export_v2).

    python consulta_gemma/v3/treino_v1v2v3_gemma2.py \
        --ta1 vetores_gemma2/TA --c1 vetores_gemma2/Claims \
        --ta2 vetores_gemma2_a2/v2_gemma2_ta.npy --c2 vetores_gemma2_a2/v2_gemma2_claims.npy \
        --v3 v3_gemma2 --dataset3 dataset_ipc_v3.csv \
        --producao ~/Downloads/patenteia_search_ref/semantic_api/ipc_models
Só precisa de numpy.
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
    """hierarquia_piloto.train_flat: logística OvR com Adam (receita da produção)."""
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


def amostra2(ta, c):
    r = rotulos_amostra2(QWEN)
    A, B = np.load(ta), np.load(c)
    assert len(A) == len(B) == len(r["numero_base"]), (len(A), len(B), len(r["numero_base"]))
    return r, tac(A, B)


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


def amostra3(pasta, dataset, A1):
    pasta = Path(pasta)
    ids = [r["numero_base"] for r in csv.DictReader(open(pasta / "v3_ids.csv", encoding="utf-8"))]
    abrir = gzip.open if str(dataset).endswith(".gz") else open
    csv.field_size_limit(sys.maxsize)
    linhas = list(csv.DictReader(abrir(dataset, "rt", encoding="utf-8")))
    assert [r["numero_base"] for r in linhas] == ids, "ordem do dataset v3 diferente da dos vetores"
    X = tac(np.load(pasta / "v3_gemma2_ta.npy"), np.load(pasta / "v3_gemma2_claims.npy"))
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
    A3 = amostra3(a.v3, a.dataset3, A1)
    tr1 = A1["idx"]["train"]
    m3g = (A3["parte"] == "train") & A3["YG"].any(1); m3s = (A3["parte"] == "train") & A3["YS"].any(1)
    print(f"treino grupo: A1 {len(tr1)} + A2 {int(r2['treino_grupo'].sum())} + A3 {int(m3g.sum())} | "
          f"subclasse: A1 {len(tr1)} + A2 {int(r2['treino_sub'].sum())} + A3 {int(m3s.sum())}", flush=True)

    conjuntos = {
        "v1v2": (np.vstack([A1["X"][tr1], X2[r2["treino_grupo"]]]), np.vstack([A1["YG"][tr1], r2["Yg2"][r2["treino_grupo"]]]),
                 np.vstack([A1["X"][tr1], X2[r2["treino_sub"]]]), np.vstack([A1["YS"][tr1], r2["Ys2"][r2["treino_sub"]]])),
        "v1v2v3": (np.vstack([A1["X"][tr1], X2[r2["treino_grupo"]], A3["X"][m3g]]),
                   np.vstack([A1["YG"][tr1], r2["Yg2"][r2["treino_grupo"]], A3["YG"][m3g]]),
                   np.vstack([A1["X"][tr1], X2[r2["treino_sub"]], A3["X"][m3s]]),
                   np.vstack([A1["YS"][tr1], r2["Ys2"][r2["treino_sub"]], A3["YS"][m3s]])),
    }
    modelos = {}
    for nome, (Xg, Yg, Xs, Ys) in conjuntos.items():
        arq = saida / f"modelo_gemma2_{nome}.npz"
        if arq.exists():
            d = np.load(arq); modelos[nome] = (d["gW"], d["gb"], d["sW"], d["sb"]); print("já treinado:", arq.name); continue
        Wg, bg = treinar(Xg, Yg); print(f"[{nome}] grupo: {len(Xg)} pedidos ({time.time() - t0:.0f}s)", flush=True)
        Ws, bs = treinar(Xs, Ys); print(f"[{nome}] subclasse: {len(Xs)} pedidos ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(arq, gW=Wg, gb=bg, sW=Ws, sb=bs)
        modelos[nome] = (Wg, bg, Ws, bs)

    # produção do pi-homol (mesmos vetores, para a comparação pareada)
    if a.producao:
        g = np.load(Path(a.producao).expanduser() / "ipc_gemma2_tr_r_main_group.npz")
        s = np.load(Path(a.producao).expanduser() / "ipc_gemma2_tr_r_subclass.npz")
        assert list(g["classes"]) == A1["G"] and list(s["classes"]) == A1["S"]
        modelos["producao"] = (g["coef"], g["intercept"], s["coef"], s["intercept"])

    sup = {"v1v2": conjuntos["v1v2"][1].sum(0), "v1v2v3": conjuntos["v1v2v3"][1].sum(0)}
    sup["producao"] = sup["v1v2"]
    partes = {"A1_validacao": (A1["X"][A1["idx"]["validation"]], A1["YG"][A1["idx"]["validation"]], A1["YS"][A1["idx"]["validation"]]),
              "A1_teste": (A1["X"][A1["idx"]["test"]], A1["YG"][A1["idx"]["test"]], A1["YS"][A1["idx"]["test"]])}
    t3 = (A3["parte"] == "test") & A3["YG"].any(1)
    partes["A3_teste"] = (A3["X"][t3], A3["YG"][t3], A3["YS"][t3])
    res, pp = {"receita": f"logística OvR, Adam, {EPOCAS} épocas, λ={LAM}, TAC Gemma 2", "metricas": {}}, {}
    for nome, (Wg, bg, Ws, bs) in modelos.items():
        res["metricas"][nome] = {}
        for parte, (X, yg, ys) in partes.items():
            og, os_ = decodificar(X, Wg, bg, Ws, bs, A1["PAI"], len(A1["S"]))
            r, p = metricas(og, os_, yg, ys, sup[nome]); res["metricas"][nome][parte] = r; pp[(nome, parte)] = p
    print("\n" + f"{'modelo':10s} {'parte':13s} {'grupo@1':>8s} {'grupo@3':>8s} {'grupo@5':>8s} {'sub@1':>7s} {'sub@3':>7s} {'rec@5 raros':>12s}")
    for nome in modelos:
        for parte in partes:
            r = res["metricas"][nome][parte]
            print(f"{nome:10s} {parte:13s} {r['grupo@1']:8.3f} {r['grupo@3']:8.3f} {r['grupo@5']:8.3f} "
                  f"{r['subclasse@1']:7.3f} {r['subclasse@3']:7.3f} {r['recall@5_raros']:12.3f}")
    res["comparacoes"] = {}
    print("\nDiferença pareada (p.p., IC 95%):")
    for base in [b for b in ("producao", "v1v2") if b in modelos]:
        for parte in ("A1_teste", "A3_teste"):
            c = {}
            for j, col in enumerate(["grupo@1", "grupo@3", "subclasse@1", "subclasse@3"]):
                d, lo, hi = bootstrap_pareado(pp[("v1v2v3", parte)][:, j], pp[(base, parte)][:, j]); c[col] = [d, lo, hi]
            res["comparacoes"][f"v1v2v3 − {base} ({parte})"] = c
            print(f"  v1v2v3 − {base:8s} {parte:9s} " + " | ".join(f"{k} {v[0]*100:+.1f} [{v[1]*100:+.1f}; {v[2]*100:+.1f}]" for k, v in c.items()))

    # exportação da 3ª rodada no formato da API
    pasta_api = saida / "ipc_models_rodada3"; pasta_api.mkdir(exist_ok=True)
    Wg, bg, Ws, bs = modelos["v1v2v3"]
    extra = {"treino": f"v1 ({len(tr1)} pedidos de 2026) + v2 ({int(r2['treino_grupo'].sum())}) + "
                       f"v3 ({int(m3g.sum())} pedidos das RPIs de 2025)", "rodada": 3}
    res["exportacao"] = {
        "main_group": exportar(pasta_api, Wg, bg, A1["G"], "main_group", A1, A1["YG"], A1["total"][A1["idx"]["validation"]], extra),
        "subclass": exportar(pasta_api, Ws, bs, A1["S"], "subclass", A1, A1["YS"], None, extra)}
    for k, v in res["exportacao"].items():
        print(f"[exportado {k}] limiar {v['limiar']:.3f} top_n {v['top_n']} | teste (só o nível) Hit@1 {v['teste_hit@1']:.3f}")
    json.dump(res, open(saida / "resultados_rodada3_gemma2.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n-> {saida}/resultados_rodada3_gemma2.json e {pasta_api}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ta1", type=Path, required=True); p.add_argument("--c1", type=Path, required=True)
    p.add_argument("--ta2", type=Path, required=True); p.add_argument("--c2", type=Path, required=True)
    p.add_argument("--v3", type=Path, required=True); p.add_argument("--dataset3", type=Path, required=True)
    p.add_argument("--producao", type=Path, help="semantic_api/ipc_models do pi-homol, para a comparação")
    p.add_argument("--saida", type=Path, default=RAIZ / "consulta_gemma/v3/saida")
    main(p.parse_args())
