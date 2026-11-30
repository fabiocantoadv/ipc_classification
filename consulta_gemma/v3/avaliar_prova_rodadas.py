#!/usr/bin/env python3
"""Prova independente (v4, 7.888 pedidos inéditos de 2024–2025) do classificador Gemma 2: produção × rodadas novas.

Mesma avaliação do notebook prova_classificador_ipc_v4.ipynb (célula 5): vetores TA do EmbeddingGemma 2
(resultados_prova_v4/vetores/gemma_TA.npy, na ordem de prova_v4_rotulos.json.gz), decodificação hierárquica,
grupo Hit@1/3/5, Precisão@5, Revocação@5 e subclasse Hit@1/3 por conjunto, e bootstrap pareado no total.
A linha "produção" tem de reproduzir resultados_prova_v4.json (Gemma 2 (produção), grupo@1 total 0,488).

    python consulta_gemma/v3/avaliar_prova_rodada3.py --vetores gemma_TA.npy --rotulos prova_v4_rotulos.json.gz \
        --producao ~/Downloads/patenteia_search_ref/semantic_api/ipc_models \
        --rodada "rodada 3=consulta_gemma/v3/saida/ipc_models_rodada3" --rodada "rodada 4=consulta_gemma/v3/saida/ipc_models_rodada4"
(a comparação pareada é da última rodada contra a produção e contra a penúltima)
"""
import argparse, gzip, json
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
U = json.load(open(RAIZ / "consulta_gemma/qwen8b/poc1_universo.json", encoding="utf-8"))
GRUPOS, SUB = U["grupos"], U["subclasses"]
gpos = {c: i for i, c in enumerate(GRUPOS)}; spos = {c: i for i, c in enumerate(SUB)}
PAI = np.array([spos[g[:4]] for g in GRUPOS]); FILHOS = [np.where(PAI == k)[0] for k in range(len(SUB))]
PUBLICADO = RAIZ / "consulta_gemma/qwen8b/resultados/resultados_prova_v4.json"


def ls(z):
    return -np.logaddexp(0, -z)


def notas(V, pasta):
    pasta = Path(pasta).expanduser()
    g = np.load(pasta / "ipc_gemma2_tr_r_main_group.npz"); s = np.load(pasta / "ipc_gemma2_tr_r_subclass.npz")
    pg = [list(g["classes"]).index(c) for c in GRUPOS]; ps = [list(s["classes"]).index(c) for c in SUB]
    X = V.astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    return (X @ g["coef"].T + g["intercept"])[:, pg], (X @ s["coef"].T + s["intercept"])[:, ps]


def avaliar(Sg, Ss, YG, YS, conjuntos):
    nota = ls(Sg) + ls(Ss)[:, PAI]
    melhor = np.full((len(nota), len(SUB)), -np.inf)
    for k, f in enumerate(FILHOS):
        if len(f):
            melhor[:, k] = nota[:, f].max(1)
    og, os_ = np.argsort(-nota, 1)[:, :5], np.argsort(-melhor, 1)[:, :3]
    hg = np.take_along_axis(YG, og, 1); hs = np.take_along_axis(YS, os_, 1)
    pp = {"g@1": hg[:, 0], "g@3": hg[:, :3].any(1), "g@5": hg.any(1), "s@1": hs[:, 0], "s@3": hs.any(1)}
    res = {}
    for c, m in conjuntos.items():
        mg, ms = m & YG.any(1), m & YS.any(1)
        res[c] = {"n": int(mg.sum()), "g@1": float(hg[mg, 0].mean()), "g@3": float(hg[mg, :3].any(1).mean()),
                  "g@5": float(hg[mg].any(1).mean()), "P@5": float(hg[mg].sum(1).mean() / 5),
                  "R@5": float((hg[mg].sum(1) / YG[mg].sum(1)).mean()),
                  "s@1": float(hs[ms, 0].mean()), "s@3": float(hs[ms].any(1).mean())}
    return res, pp


def main(a):
    rot = json.load(gzip.open(a.rotulos, "rt", encoding="utf-8"))
    V = np.load(a.vetores)
    assert len(V) == len(rot), (len(V), len(rot))
    N = len(rot)
    YG = np.zeros((N, len(GRUPOS)), bool); YS = np.zeros((N, len(SUB)), bool)
    for i, r in enumerate(rot):
        YG[i, [gpos[g] for g in r["grupos"]]] = True; YS[i, [spos[s] for s in r["subclasses"]]] = True
    am = np.array([r["amostra"] for r in rot])
    conj = {"Publicação 2024-25": am == "pub2024_25", "Depósito 2024": am == "dep2024",
            "Depósito 2025": am == "dep2025", "TOTAL": np.ones(N, bool)}
    R, P = {}, {}
    rodadas = [("produção (rodada 2)", a.producao)] + [tuple(x.split("=", 1)) for x in a.rodada]
    for nome, pasta in rodadas:
        R[nome], P[nome] = avaliar(*notas(V, pasta), YG, YS, conj)
    ultima = rodadas[-1][0]

    pub = json.load(open(PUBLICADO))["resultados"]["Gemma 2 (produção)"]["TOTAL"]
    rep = R["produção (rodada 2)"]["TOTAL"]
    print(f"conferência com a prova publicada: grupo@1 {rep['g@1']:.3f} (publicado {pub['g@1']:.3f}) | "
          f"subclasse@1 {rep['s@1']:.3f} (publicado {pub['s@1']:.3f})\n")
    print(f"{'conjunto':20s} {'modelo':20s} {'n':>5s} {'g@1':>6s} {'g@3':>6s} {'g@5':>6s} {'P@5':>6s} {'R@5':>6s} {'s@1':>6s} {'s@3':>6s}")
    for c in conj:
        for nome in R:
            r = R[nome][c]
            print(f"{c:20s} {nome:20s} {r['n']:5d} " + " ".join(f"{r[k]:6.3f}" for k in ("g@1", "g@3", "g@5", "P@5", "R@5", "s@1", "s@3")))
    mg = YG.any(1); ms = YS.any(1); comp = {}
    bases = [rodadas[0][0]] + ([rodadas[-2][0]] if len(rodadas) > 2 else [])
    for base in bases:
        rng = np.random.default_rng(0); comp[base] = {}
        print(f"\n{ultima} − {base}, total (p.p., IC 95%):")
        for k in ("g@1", "g@3", "g@5", "s@1", "s@3"):
            m = ms if k.startswith("s") else mg
            d = P[ultima][k][m].astype(float) - P[base][k][m].astype(float)
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5]); comp[base][k] = [float(d.mean()), float(lo), float(hi)]
            print(f"  {k}: {d.mean()*100:+.1f} [{lo*100:+.1f}; {hi*100:+.1f}]")
    saida = Path(rodadas[-1][1]).expanduser().parent / f"resultados_prova_v4_{ultima.replace(' ', '')}.json"
    json.dump({"resultados": R, "comparacao_total": comp}, open(saida, "w"), ensure_ascii=False, indent=1)
    print("\n->", saida)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vetores", type=Path, required=True); p.add_argument("--rotulos", type=Path, required=True)
    p.add_argument("--producao", type=Path, required=True)
    p.add_argument("--rodada", action="append", required=True, help='"nome=pasta com os .npz" (repetível, em ordem)')
    main(p.parse_args())
