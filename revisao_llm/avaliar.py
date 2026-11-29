"""Avaliação da revisão por LLM: preditor sozinho × preditor + LLM, nos mesmos pedidos.

Métricas (acerto = coincide com qualquer IPC verdadeira do pedido, como no resto do projeto):
- subclasse@1, @3 e grupo@1, @3, @5 — antes (ordem do preditor) e depois (ordem da LLM), com bootstrap pareado;
- teto: grupo@K dos K candidatos (a LLM da etapa 1 só reordena, então não passa disso);
- símbolo@1, @3 (etapa 2): o símbolo sugerido é exatamente uma IPC verdadeira (subgrupo ou grupo principal);
- símbolo@1, @3 "na linha": o sugerido é ancestral ou descendente de uma IPC verdadeira dentro do mesmo grupo;
- símbolo@3 sobre os pedidos cujo grupo certo foi para a etapa 2 (isola a escolha do subgrupo);
- pedidos com IPC verdadeira que não existe mais na 2026.01 são contados à parte.

Uso:
    python revisao_llm/avaliar.py --revisao revisao_llm/saida/revisao_qwen38_27b.jsonl
"""
from __future__ import annotations
import argparse, csv, gzip, json, sys
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from revisao_llm.ipc_db import IPC  # noqa: E402

ROTULOS = RAIZ / "consulta_gemma/qwen8b/poc1_rotulos.csv.gz"


def bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, semente: int = 0) -> tuple[float, float, float]:
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(semente)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), *map(float, np.percentile(boot, [2.5, 97.5]))


def grupo_de(c: str) -> str:
    return c.split("/")[0] + "/00" if "/" in c else c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revisao", type=Path, required=True)
    ap.add_argument("--ipc", type=Path, default=RAIZ / "revisao_llm/ipc_20260101.sqlite")
    ap.add_argument("--saida", type=Path, help="JSON com as métricas (padrão: <revisao>_metricas.json)")
    a = ap.parse_args()

    ipc, norm = IPC(a.ipc), IPC.normalizar
    verdade = {r["numero_pedido"]: [norm(c) for c in r["ipc"].split(";") if c.strip()]
               for r in csv.DictReader(gzip.open(ROTULOS, "rt", encoding="utf-8"))}
    revs = [json.loads(l) for l in open(a.revisao, encoding="utf-8") if l.strip()]
    assert revs, "arquivo de revisão vazio"

    linhas = []
    for r in revs:
        v = verdade[r["numero_pedido"]]
        vs, vg = {c[:4] for c in v}, {grupo_de(c) for c in v}
        anc = {c: set(ipc.ancestrais(c)) for c in v if ipc.existe(c)}

        def na_linha(s: str) -> bool:
            return any(s == c or s in an or c in set(ipc.ancestrais(s)) for c, an in anc.items()
                       if grupo_de(s) == grupo_de(c))

        cs, cg = r["candidatos"]["subclasses"], r["candidatos"]["grupos"]
        ls, lg, sim = r["llm"]["subclasses"], r["llm"]["grupos"], r["llm"]["simbolos"]
        h = lambda lista, alvo, k: any(x in alvo for x in lista[:k])  # noqa: E731
        linhas.append({
            "pre_s1": h(cs, vs, 1), "pre_s3": h(cs, vs, 3),
            "pre_g1": h(cg, vg, 1), "pre_g3": h(cg, vg, 3), "pre_g5": h(cg, vg, 5),
            "llm_s1": h(ls, vs, 1), "llm_s3": h(ls, vs, 3),
            "llm_g1": h(lg, vg, 1), "llm_g3": h(lg, vg, 3), "llm_g5": h(lg, vg, 5),
            "teto_g": h(cg, vg, len(cg)),
            "sim1": h(sim, set(v), 1), "sim3": h(sim, set(v), 3),
            "sim1_linha": any(na_linha(s) for s in sim[:1]), "sim3_linha": any(na_linha(s) for s in sim[:3]),
            "grupo_na_etapa2": any(g in vg for g in r["llm"]["grupos_etapa2"]),
            "ipc_obsoleta": any(not ipc.existe(c) for c in v),
            "json_ok": all(r["json_ok"].values()),
            "tokens": sum((r["bruto"][e]["uso"] or {}).get("total_tokens", 0) for e in ("etapa1", "etapa2")),
            "segundos": sum(r["bruto"][e]["segundos"] for e in ("etapa1", "etapa2")),
        })
    M = {k: np.array([l[k] for l in linhas]) for k in linhas[0]}
    n = len(linhas)
    res = {"n": n, "modelo": revs[0].get("modelo"), "pensar": revs[0].get("pensar"),
           "json_ok": float(M["json_ok"].mean()), "ipc_obsoleta": int(M["ipc_obsoleta"].sum()),
           "tokens_medio": float(M["tokens"].mean()), "segundos_medio": float(M["segundos"].mean()),
           "teto_grupo@K": float(M["teto_g"].mean()), "comparacao": {}, "etapa2": {}}

    print(f"{n} pedidos | modelo {res['modelo']} | pensar={res['pensar']} | JSON válido {res['json_ok']:.0%} | "
          f"{res['tokens_medio']:.0f} tokens e {res['segundos_medio']:.1f} s por pedido")
    print(f"teto da etapa 1 (grupo certo entre os candidatos): {res['teto_grupo@K']:.3f}\n")
    print(f"{'métrica':12s} {'preditor':>9s} {'+ LLM':>9s} {'dif. (p.p.)':>12s}   IC 95%")
    for k in ("s1", "s3", "g1", "g3", "g5"):
        d, lo, hi = bootstrap(M[f"llm_{k}"], M[f"pre_{k}"])
        nome = {"s": "subclasse@", "g": "grupo@"}[k[0]] + k[1]
        res["comparacao"][nome] = {"preditor": float(M[f"pre_{k}"].mean()), "llm": float(M[f"llm_{k}"].mean()),
                                   "dif": d, "ic95": [lo, hi]}
        print(f"{nome:12s} {M[f'pre_{k}'].mean():9.3f} {M[f'llm_{k}'].mean():9.3f} {100 * d:+12.1f}   "
              f"[{100 * lo:+.1f}; {100 * hi:+.1f}]")

    sub = M["grupo_na_etapa2"]
    res["etapa2"] = {
        "simbolo@1": float(M["sim1"].mean()), "simbolo@3": float(M["sim3"].mean()),
        "simbolo@1_na_linha": float(M["sim1_linha"].mean()), "simbolo@3_na_linha": float(M["sim3_linha"].mean()),
        "grupo_certo_na_etapa2": float(sub.mean()),
        "simbolo@3_dado_grupo_certo": float(M["sim3"][sub].mean()) if sub.any() else None,
    }
    print("\nEtapa 2 (subgrupos):")
    for k, v in res["etapa2"].items():
        print(f"  {k:28s} {v:.3f}" if v is not None else f"  {k:28s} —")
    if res["ipc_obsoleta"]:
        print(f"\n{res['ipc_obsoleta']} pedidos têm alguma IPC verdadeira que não existe na 2026.01.")

    saida = a.saida or a.revisao.with_name(a.revisao.stem + "_metricas.json")
    json.dump(res, open(saida, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n-> {saida}")


if __name__ == "__main__":
    main()
