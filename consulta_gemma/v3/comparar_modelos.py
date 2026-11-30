#!/usr/bin/env python3
"""Comparação pareada entre dois classificadores (modelos de embeddings diferentes) nos mesmos pedidos.

Para cada modelo: vetores TA e C da Amostra 1 (teste), opcionalmente das Amostras 3 e 4 (teste), os vetores TA da prova
e os pesos (pasta da API do pi-homol ou .npz do repositório). A decodificação hierárquica é a mesma do treino.
Níveis: seção e classe derivadas do ranking de subclasses (escore da melhor subclasse), subclasse e grupo.
Diferença de B − A por pedido, com IC 95% por bootstrap (2.000 reamostragens).

    python consulta_gemma/v3/comparar_modelos.py \\
      --modelo "nome=Gemma 2 r4;ta1=vetores_gemma2/TA;c1=vetores_gemma2/Claims;pesos=consulta_gemma/v3/modelos;prova=gemma_TA.npy;v3=v3_gemma2;a4=a4_gemma2" \\
      --modelo "nome=Qwen 4B r4;ta1=qwen4b_a1/4B_TA;c1=qwen4b_a1/4B_C;pesos=consulta_gemma/v3/modelos/modelo_qwen4b_media_v1v2v3a4.npz;prova=qwen3-4b_TA.npy;v3=qwen4b_v3/4B/TA,qwen4b_v3/4B/C;a4=qwen4b_a4/4B/TA,qwen4b_a4/4B/C"
"""
import argparse, gzip, json, sys
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from treino_rodadas import amostra1, amostra_nova, decodificar, log_sig  # noqa: E402

METRICAS = ("secao@1", "secao@3", "classe@1", "classe@3", "subclasse@1", "subclasse@3", "grupo@1", "grupo@3", "grupo@5")
DATASETS = {"v3": RAIZ / "dataset_ipc_v3.csv", "a4": RAIZ / "dataset_ipc_a4.csv"}


def pesos(caminho, G, S):
    caminho = Path(caminho).expanduser()
    if caminho.is_dir():
        g = np.load(caminho / "ipc_gemma2_tr_r_main_group.npz"); s = np.load(caminho / "ipc_gemma2_tr_r_subclass.npz")
        Wg, bg, cg, Ws, bs, cs = g["coef"], g["intercept"], list(g["classes"]), s["coef"], s["intercept"], list(s["classes"])
    else:
        z = np.load(caminho, allow_pickle=True)
        Wg, bg, cg = z["grupo_W"], z["grupo_b"], [str(x) for x in z["grupos"]]
        Ws, bs, cs = z["subclasse_W"], z["subclasse_b"], [str(x) for x in z["subclasses"]]
    pg = [cg.index(c) for c in G]; ps = [cs.index(c) for c in S]
    return Wg[pg], bg[pg], Ws[ps], bs[ps]


def agrupar(melhor, S, nivel):
    """Escore de cada classe (nivel=3) ou seção (nivel=1) = melhor subclasse dentro dela (mesma regra subclasse ← grupo)."""
    rot = sorted({s[:nivel] for s in S})
    M = np.zeros((len(S), len(rot)), bool)
    for i, s in enumerate(S):
        M[i, rot.index(s[:nivel])] = True
    esc = np.stack([melhor[:, M[:, j]].max(1) for j in range(len(rot))], 1)
    return esc, M


def acertos(X, YG, YS, W, PAI, S):
    nS = len(S)
    og, os_ = decodificar(X, *W, PAI, nS)
    hg = np.take_along_axis(YG, og, 1); hs = np.take_along_axis(YS, os_, 1)
    r = {"secao@1": None, "secao@3": None, "classe@1": None, "classe@3": None,
         "grupo@1": hg[:, 0], "grupo@3": hg[:, :3].any(1), "grupo@5": hg.any(1),
         "subclasse@1": hs[:, 0], "subclasse@3": hs.any(1)}
    # ranking completo de subclasses (decodificar devolve só as 3 primeiras)
    Wg, bg, Ws, bs = W
    nota = log_sig(X @ Wg.T + bg) + log_sig(X @ Ws.T + bs)[:, PAI]
    melhor = np.full((len(X), nS), -np.inf)
    for k in range(nS):
        f = np.where(PAI == k)[0]
        if len(f):
            melhor[:, k] = nota[:, f].max(1)
    for nivel, nome, ks in ((1, "secao", (1, 3)), (3, "classe", (1, 3))):
        esc, M = agrupar(melhor, S, nivel)
        Y = (YS.astype(np.int32) @ M) > 0
        h = np.take_along_axis(Y, np.argsort(-esc, 1)[:, :max(ks)], 1)
        for k in ks:
            r[f"{nome}@{k}"] = h[:, :k].any(1)
    return r


def main(a):
    specs = [dict(x.split("=", 1) for x in m.split(";")) for m in a.modelo]
    assert len(specs) == 2, "informe dois --modelo"
    res = {}
    for sp in specs:
        A1 = amostra1(sp["ta1"], sp["c1"])
        W = pesos(sp["pesos"], A1["G"], A1["S"])
        te = A1["idx"]["test"]
        r = {"A1_teste": acertos(A1["X"][te], A1["YG"][te], A1["YS"][te], W, A1["PAI"], A1["S"])}
        for pre in ("v3", "a4"):
            if pre in sp:
                A = amostra_nova(pre, sp[pre], DATASETS[pre], A1)
                t = (A["parte"] == "test") & A["YG"].any(1)
                r[f"{pre}_teste"] = acertos(A["X"][t], A["YG"][t], A["YS"][t], W, A1["PAI"], A1["S"])
        if "prova" in sp:
            rot = json.load(gzip.open(RAIZ / "prova_v4_rotulos.json.gz", "rt", encoding="utf-8"))
            gp = {c: i for i, c in enumerate(A1["G"])}; spos = {c: i for i, c in enumerate(A1["S"])}
            YG = np.zeros((len(rot), len(A1["G"])), bool); YS = np.zeros((len(rot), len(A1["S"])), bool)
            for i, x in enumerate(rot):
                YG[i, [gp[g] for g in x["grupos"]]] = True; YS[i, [spos[s] for s in x["subclasses"]]] = True
            V = np.load(sp["prova"]).astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True)
            m = YG.any(1)       # mesma regra da prova (pedidos com grupo no universo)
            r["prova"] = acertos(V[m], YG[m], YS[m], W, A1["PAI"], A1["S"])
        res[sp["nome"]] = r
        print(f"[{sp['nome']}] " + " | ".join(f"{p}: grupo@1 {v['grupo@1'].mean():.3f}" for p, v in r.items()), flush=True)

    na, nb = [s["nome"] for s in specs]
    rng = np.random.default_rng(0); saida = {}
    print(f"\n{nb} − {na} (p.p., IC 95%, pareado):")
    for parte in [p for p in res[na] if p in res[nb]]:
        saida[parte] = {}
        linha = []
        for k in METRICAS:
            A, B = res[na][parte][k].astype(float), res[nb][parte][k].astype(float)
            assert len(A) == len(B), (parte, len(A), len(B))
            d = B - A
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            saida[parte][k] = {"A": float(A.mean()), "B": float(B.mean()), "dif": float(d.mean()), "ic95": [float(lo), float(hi)]}
            linha.append(f"{k:12s} {A.mean():.3f} → {B.mean():.3f}  {d.mean()*100:+.1f} [{lo*100:+.1f}; {hi*100:+.1f}]")
        print(f"  {parte:9s} (n={len(d)}):\n    " + "\n    ".join(linha))
    destino = RAIZ / "consulta_gemma/v3/resultados" / a.saida
    json.dump({"A": na, "B": nb, "comparacao": saida}, open(destino, "w"), ensure_ascii=False, indent=1)
    print("\n->", destino)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", action="append", required=True, help='"nome=…;ta1=…;c1=…;pesos=…;prova=…;v3=…;a4=…"')
    p.add_argument("--saida", default="comparacao_gemma2_qwen4b_rodada4_niveis.json")
    main(p.parse_args())
