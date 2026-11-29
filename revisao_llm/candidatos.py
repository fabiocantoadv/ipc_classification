"""Etapa 0 — candidatos do preditor (classificador hierárquico) para a revisão pela LLM.

Lê os vetores TA e C de um modelo de embeddings, aplica um classificador com a decodificação hierárquica do projeto
e grava, para cada pedido de uma partição da Amostra 1, os K melhores grupos e subclasses:

    {"numero_pedido": "0704182",
     "grupos":     [{"codigo": "A61K 31/495", "nota": -0.41}, ...],     # K_GRUPOS, ordem do preditor
     "subclasses": [{"codigo": "A61K", "nota": -0.12}, ...]}            # K_SUBCLASSES

Dois tipos de classificador:
- --pi-homol DIR: o classificador de PRODUÇÃO do patenteia_search (pi-homol), Gemma 2 TAC v1+v2 —
  semantic_api/ipc_models/ipc_gemma2_tr_r_{main_group,subclass}.npz, com a mesma lógica do ipc_classifier.predict
  (nota = log σ(grupo) + log σ(subclasse-mãe); subclasse ordenada pelo melhor grupo);
- --modelo ARQ.npz: os pesos deste repositório (modelo_{qwen06b,qwen4b,qwen8b,bgem3}_media_v1v2.npz).

Uso com o classificador do pi-homol (vetores Gemma 2 do Drive, Embeddings/Amostra_1/EmbeddingGemma_2_a1,
extraídos com `tar --zstd -xf EmbeddingGemma_2_a1_TA.tar.zst` e o mesmo para Claims):
    python revisao_llm/candidatos.py --ta TA --c Claims \
        --pi-homol ~/Downloads/patenteia_search_ref/semantic_api/ipc_models \
        --particao test --saida revisao_llm/saida/candidatos_gemma2_pihomol_test.jsonl

Uso com o Qwen 8B (vetores do Drive, Embeddings/Amostra_1/Qwen_8B_a1):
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
from consulta_gemma.qwen8b.comum import media_normalizada  # noqa: E402
from revisao_llm.ipc_db import IPC  # noqa: E402

ROTULOS = RAIZ / "consulta_gemma/qwen8b/poc1_rotulos.csv.gz"


def log_sig(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -z)


def ler_vetores(pasta: Path) -> tuple[np.ndarray, list[str]]:
    """embeddings*.npy + o CSV de identificadores de cada bloco (pedidos*.csv ou ids*.csv), em qualquer subpasta;
    a coluna do identificador é numero_pedido (ou id/numero_base/a 1ª coluna)."""
    pasta = Path(pasta).expanduser()
    embs = sorted(pasta.rglob("embeddings*.npy")) or sorted(pasta.rglob("*.npy"))
    assert embs, f"nenhum .npy em {pasta}"
    vetores, ids = [], []
    for e in embs:
        cands = [e.with_name(e.name.replace("embeddings", pre).replace(".npy", ".csv")) for pre in ("pedidos", "ids")]
        p = next((c for c in cands if c.exists()), None)
        if p is None:
            csvs = sorted(e.parent.glob("pedidos*.csv")) + sorted(e.parent.glob("ids*.csv"))
            assert len(embs) == 1 and len(csvs) == 1, f"sem CSV de identificadores para {e}"
            p = csvs[0]
        linhas = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        col = next((c for c in ("numero_pedido", "id", "numero_base") if linhas and c in linhas[0]),
                   next(iter(linhas[0])) if linhas else None)
        lidos = [r[col].strip() for r in linhas]
        v = np.load(e)
        assert len(lidos) == len(v), (str(e), len(lidos), len(v))
        vetores.append(v); ids += lidos
    return np.vstack(vetores), ids


def alinhar(pasta: Path, ids: list[str]) -> np.ndarray:
    V, lidos = ler_vetores(pasta)
    pos = {n: i for i, n in enumerate(lidos)}
    faltam = [n for n in ids if n not in pos]
    assert not faltam, f"{len(faltam)} pedidos sem vetor em {pasta}, ex.: {faltam[:5]}"
    return V[[pos[n] for n in ids]]


def pesos_repositorio(arq: Path) -> dict:
    m = np.load(arq, allow_pickle=True)
    return {"gW": m["grupo_W"], "gb": m["grupo_b"], "sW": m["subclasse_W"], "sb": m["subclasse_b"],
            "grupos": [str(g) for g in m["grupos"]], "subclasses": [str(s) for s in m["subclasses"]],
            "origem": arq.name}


def pesos_pi_homol(pasta: Path, escopo: str = "tr_r") -> dict:
    pasta = Path(pasta).expanduser()
    g = np.load(pasta / f"ipc_gemma2_{escopo}_main_group.npz")
    s = np.load(pasta / f"ipc_gemma2_{escopo}_subclass.npz")
    return {"gW": g["coef"], "gb": g["intercept"], "sW": s["coef"], "sb": s["intercept"],
            "grupos": [str(c) for c in g["classes"]], "subclasses": [str(c) for c in s["classes"]],
            "origem": f"pi-homol {escopo} ({str(g['weights_sha256'])[:12]} / {str(s['weights_sha256'])[:12]})"}


def decodificar(X: np.ndarray, P: dict) -> tuple[np.ndarray, np.ndarray]:
    """Igual ao ipc_classifier.predict do pi-homol: grupo sem subclasse no modelo usa a menor margem de subclasse;
    subclasse sem grupo usa a própria margem com a menor margem de grupo."""
    zg = X @ P["gW"].T + P["gb"]; zs = X @ P["sW"].T + P["sb"]
    spos = {c: i for i, c in enumerate(P["subclasses"])}
    pai = np.array([spos.get(g[:4], -1) for g in P["grupos"]])
    zpai = np.where(pai >= 0, zs[:, np.clip(pai, 0, None)], zs.min(1, keepdims=True))
    nota = log_sig(zg) + log_sig(zpai)
    melhor = log_sig(zs) + log_sig(zg.min(1, keepdims=True))
    for k in range(len(P["subclasses"])):
        f = np.where(pai == k)[0]
        if len(f):
            melhor[:, k] = nota[:, f].max(1)
    return nota, melhor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ta", type=Path, required=True)
    ap.add_argument("--c", type=Path, required=True)
    grupo = ap.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--modelo", type=Path, help="pesos deste repositório (modelo_*_media_v1v2.npz)")
    grupo.add_argument("--pi-homol", type=Path, help="semantic_api/ipc_models do patenteia_search (Gemma 2)")
    ap.add_argument("--escopo", default="tr_r", help="escopo do modelo do pi-homol (tr_r = TAC)")
    ap.add_argument("--particao", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--k-grupos", type=int, default=10)
    ap.add_argument("--k-subclasses", type=int, default=5)
    ap.add_argument("--saida", type=Path, required=True)
    a = ap.parse_args()

    linhas = [r for r in csv.DictReader(gzip.open(ROTULOS, "rt", encoding="utf-8")) if r["split"] == a.particao]
    ids = [r["numero_pedido"] for r in linhas]
    X = media_normalizada(alinhar(a.ta, ids), alinhar(a.c, ids))

    P = pesos_pi_homol(a.pi_homol, a.escopo) if a.pi_homol else pesos_repositorio(a.modelo)
    assert X.shape[1] == P["gW"].shape[1], f"vetores com {X.shape[1]} dimensões; o classificador espera {P['gW'].shape[1]}"
    grupos = [IPC.normalizar(g) for g in P["grupos"]]
    subclasses = P["subclasses"]
    nota, melhor = decodificar(X, P)
    print("classificador:", P["origem"])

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
