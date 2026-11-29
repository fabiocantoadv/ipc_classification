#!/usr/bin/env python3
"""Monta a Amostra 3 (dataset_ipc_v3) a partir de claims_2025_com_ipcs_ta.csv: RPIs de abr–dez/2025
(A2, B1, U2, Y1...), reivindicações extraídas dos PDFs, IPC, título e resumo do patentes_v4.

Saem: pedidos sem IPC, sem título ou sem resumo; os que já estão nas Amostras 1 e 2 (pelo número) e os que
repetem título + resumo de um pedido da Amostra 1; opcionalmente os da prova independente (--excluir).
Divisão 80/10/10 estratificada pela 1ª subclasse, com duplicados (mesmo título + resumo) sempre na mesma parte.
Os IPC ficam como vieram; a atualização pela concordância é feita no treino, como na Amostra 2.

    python3 preparacao_dados/montar_dataset_v3.py \
        --entrada ~/Documents/ChatGPT/claims_2025/claims_2025_com_ipcs_ta.csv \
        --amostra1 metadados_TAC_amostra_1.csv [--excluir lista_prova.txt] --saida dataset_ipc_v3.csv
"""
import argparse, csv, gzip, hashlib, io, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]


def chave_texto(t, r):
    return hashlib.sha1(re.sub(r"\W+", " ", f"{t} {r}".lower()).strip().encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entrada", type=Path, required=True)
    p.add_argument("--amostra1", type=Path, default=RAIZ / "metadados_TAC_amostra_1.csv")
    p.add_argument("--excluir", type=Path, nargs="*", default=[], help="arquivos com números a excluir (um por linha ou CSV com numero_base/numero_pedido)")
    p.add_argument("--saida", type=Path, default=RAIZ / "dataset_ipc_v3.csv")
    p.add_argument("--semente", type=int, default=42)
    a = p.parse_args()
    csv.field_size_limit(sys.maxsize)

    a1_ids, a1_txt = set(), set()
    for r in csv.DictReader(open(a.amostra1, encoding="utf-8-sig")):
        a1_ids.add(r["numero_pedido"].strip()); a1_txt.add(chave_texto(r["titulo"], r["resumo"]))
    a2_ids = {str(x) for x in np.load(RAIZ / "consulta_gemma/qwen8b/vetores/v2_rotulos_e_ref.npz", allow_pickle=True)["numero_base"]}
    excl, excl_txt = set(), set()
    for f in a.excluir:
        f = Path(f).expanduser()
        txt = (gzip.open(f, "rt", encoding="utf-8-sig") if f.suffix == ".gz" else open(f, encoding="utf-8-sig")).read()
        cab = txt.split("\n", 1)[0]
        if "titulo" in cab and "resumo" in cab:        # CSV com texto (ex.: prova_v4_ineditos.csv.gz)
            for r in csv.DictReader(io.StringIO(txt)):
                excl.add(re.sub(r"\D", "", r.get("numero_pedido") or r.get("numero_base") or ""))
                excl_txt.add(chave_texto(r["titulo"], r["resumo"]))
                excl_txt.add(chave_texto("", r["resumo"]))
        else:
            excl |= set(re.findall(r"\d{12}|(?<!\d)\d{7}(?!\d)", txt))

    linhas = list(csv.DictReader(io.StringIO(a.entrada.read_text(encoding="utf-8-sig").replace("\x00", ""))))
    saida, motivo = [], Counter()
    for r in linhas:
        nb = r["numero_base"].strip()
        ipc = json.loads(r["ipc_json"] or "[]")
        t, s = (r["title"] or "").strip(), (r["abstract"] or "").strip()
        if not ipc: motivo["sem IPC"] += 1; continue
        if not t or not s: motivo["sem título ou resumo"] += 1; continue
        if nb in a1_ids: motivo["na Amostra 1 (número)"] += 1; continue
        if nb in a2_ids: motivo["na Amostra 2 (número)"] += 1; continue
        if nb in excl: motivo["na prova (número)"] += 1; continue
        k = chave_texto(t, s)
        if k in a1_txt: motivo["na Amostra 1 (título+resumo)"] += 1; continue
        if k in excl_txt or chave_texto("", s) in excl_txt: motivo["na prova (texto)"] += 1; continue
        saida.append({"numero_base": nb, "pedido": r["pedido"], "kind": r["kind"], "rpi": r["rpi"],
                      "titulo": t, "resumo": s, "reivindicacoes": r["reivindicacoes"],
                      "ipc": "; ".join(ipc), "_grupo": k, "_sub": ipc[0][:4]})

    # divisão 80/10/10 estratificada pela 1ª subclasse, por grupo de duplicados
    grupos = defaultdict(list)
    for i, r in enumerate(saida):
        grupos[r["_grupo"]].append(i)
    por_sub = defaultdict(list)
    for k, idx in grupos.items():
        por_sub[saida[idx[0]]["_sub"]].append(k)
    rng = np.random.default_rng(a.semente)
    for sub in sorted(por_sub):
        ks = sorted(por_sub[sub]); rng.shuffle(ks)
        n = len(ks); n_te = int(round(0.1 * n)); n_va = int(round(0.1 * n))
        for j, k in enumerate(ks):
            parte = "test" if j < n_te else "validation" if j < n_te + n_va else "train"
            for i in grupos[k]:
                saida[i]["split"] = parte

    campos = ["numero_base", "pedido", "kind", "rpi", "titulo", "resumo", "reivindicacoes", "ipc", "split"]
    with open(a.saida, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore"); w.writeheader(); w.writerows(saida)
    print(f"entrada {len(linhas)} | saída {len(saida)} | duplicados internos (título+resumo): {len(saida) - len(grupos)}")
    print("excluídos:", dict(motivo))
    print("partições:", dict(Counter(r["split"] for r in saida)))
    print("tipos:", dict(Counter(r["kind"] for r in saida)))
    print("->", a.saida)


if __name__ == "__main__":
    main()
