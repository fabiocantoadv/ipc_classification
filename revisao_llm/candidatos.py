"""Etapa 0 — candidatos do preditor (classificador hierárquico) para a revisão pela LLM.

Lê os vetores TA e C de um modelo de embeddings, aplica os pesos v1+v2 (modelo_*_media_v1v2.npz) com a decodificação
hierárquica do projeto e grava, para cada pedido de uma partição da Amostra 1, os K melhores grupos e subclasses:

    {"numero_pedido": "0704182",
     "grupos":     [{"codigo": "A61K 31/495", "nota": -0.41}, ...],     # K_GRUPOS, ordem do preditor
     "subclasses": [{"codigo": "A61K", "nota": -0.12}, ...]}            # K_SUBCLASSES

Uso (vetores do Drive, Embeddings/Amostra_1/Qwen_8B_a1):
    python revisao_llm/candidatos.py \
        --ta Embeddings/Amostra_1/Qwen_8B_a1/8B_TA --c Embeddings/Amostra_1/Qwen_8B_a1/8B_C \
        --modelo consulta_gemma/qwen8b/modelos/modelo_qwen8b_media_v1v2.npz \
        --particao test --saida revisao_llm/saida/candidatos_qwen8b_test.jsonl
"""
from __future__ import annotations
import argparse, csv, gzip, json, sys
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from consulta_gemma.qwen8b.comum import ler_vetores, media_normalizada  # noqa: E402
from revisao_llm.ipc_db import IPC  # noqa: E402

ROTULOS = RAIZ / "consulta_gemma/qwen8b/poc1_rotulos.csv.gz"


def log_sig(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -z)


def alinhar(pasta: Path, ids: list[str]) -> np.ndarray:
    V, lidos = ler_vetores(pasta)
    pos = {n: i for i, n in enumerate(lidos)}
    faltam = [n for n in ids if n not in pos]
    assert not faltam, f"{len(faltam)} pedidos sem vetor em {pasta}, ex.: {faltam[:5]}"
    return V[[pos[n] for n in ids]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ta", type=Path, required=True)
    ap.add_argument("--c", type=Path, required=True)
    ap.add_argument("--modelo", type=Path, required=True)
    ap.add_argument("--particao", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--k-grupos", type=int, default=10)
    ap.add_argument("--k-subclasses", type=int, default=5)
    ap.add_argument("--saida", type=Path, required=True)
    a = ap.parse_args()

    linhas = [r for r in csv.DictReader(gzip.open(ROTULOS, "rt", encoding="utf-8")) if r["split"] == a.particao]
    ids = [r["numero_pedido"] for r in linhas]
    X = media_normalizada(alinhar(a.ta, ids), alinhar(a.c, ids))

    m = np.load(a.modelo, allow_pickle=True)
    norm = IPC.normalizar
    grupos = [norm(str(g)) for g in m["grupos"]]
    subclasses = [str(s) for s in m["subclasses"]]
    spos = {s: i for i, s in enumerate(subclasses)}
    pai = np.array([spos[g[:4]] for g in grupos])
    nota = log_sig(X @ m["grupo_W"].T + m["grupo_b"]) + log_sig(X @ m["subclasse_W"].T + m["subclasse_b"])[:, pai]
    melhor = np.full((len(X), len(subclasses)), -np.inf)
    for k in range(len(subclasses)):
        f = np.where(pai == k)[0]
        if len(f):
            melhor[:, k] = nota[:, f].max(1)

    a.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(a.saida, "w", encoding="utf-8") as out:
        for i, n in enumerate(ids):
            og = np.argsort(-nota[i])[:a.k_grupos]
            os_ = np.argsort(-melhor[i])[:a.k_subclasses]
            out.write(json.dumps({
                "numero_pedido": n,
                "grupos": [{"codigo": grupos[j], "nota": round(float(nota[i, j]), 4)} for j in og],
                "subclasses": [{"codigo": subclasses[j], "nota": round(float(melhor[i, j]), 4)} for j in os_],
            }, ensure_ascii=False) + "\n")
    print(f"{len(ids)} pedidos ({a.particao}) -> {a.saida}")


if __name__ == "__main__":
    main()
