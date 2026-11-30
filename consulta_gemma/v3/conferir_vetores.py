#!/usr/bin/env python3
"""Confere vetores recém-gerados contra vetores de referência do mesmo modelo (cosseno por pedido, pelo identificador).

Uso típico na H200, antes de gerar uma amostra inteira: gerar os vetores dos 24 pedidos de conferencia_a1.csv com o
embeddings_qwen3.ipynb e comparar com os vetores da Amostra 1 que já foram usados no treino:

    python conferir_vetores.py --novos conf/4B/TA --referencia qwen4b_a1/4B_TA
    python conferir_vetores.py --novos conf/4B/C  --referencia qwen4b_a1/4B_C

Cosseno ≥ 0,999 em todos os pedidos = mesmo texto, mesmo modelo e mesmo pooling (diferenças mínimas vêm de bf16/lotes).
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revisao_llm.candidatos import ler_vetores  # noqa: E402


def main(a):
    N, inov = ler_vetores(a.novos); R, iref = ler_vetores(a.referencia)
    pos = {n: i for i, n in enumerate(iref)}
    comuns = [n for n in inov if n in pos]
    assert comuns, "nenhum pedido em comum"
    A = N[[inov.index(n) for n in comuns]].astype(np.float32); B = R[[pos[n] for n in comuns]].astype(np.float32)
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
    cos = (A * B).sum(1)
    print(f"{len(comuns)} pedidos | cosseno mín {cos.min():.5f} | médio {cos.mean():.5f}")
    for n, c in sorted(zip(comuns, cos), key=lambda x: x[1])[:3]:
        print(f"  {n}: {c:.5f}")
    ok = cos.min() >= a.limite
    print("CONFERÊNCIA OK" if ok else f"ATENÇÃO: cosseno abaixo de {a.limite} — não gere a amostra inteira antes de entender")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--novos", type=Path, required=True); p.add_argument("--referencia", type=Path, required=True)
    p.add_argument("--limite", type=float, default=0.999)
    main(p.parse_args())
