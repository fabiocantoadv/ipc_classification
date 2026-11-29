"""Monta um banco SQLite com o esquema completo da IPC (master file da OMPI), em inglês e português.

Entrada: os dois XML do esquema (formato ipc_scheme_3-1.xsd), por exemplo
    EN_ipc_scheme_20260101.xml  (OMPI)
    PT_ipc_scheme_20260101.xml  (tradução do INPI, mesma estrutura)

Saída: ipc_20260101.sqlite com as tabelas

    simbolo   uma linha por símbolo (seção, classe, subclasse, grupo principal, subgrupo)
              codigo       'A61K 31/496'   (formato usado no projeto)
              codigo_mf    'A61K0031496000' (formato do master file)
              tipo         secao | classe | subclasse | grupo | subgrupo
              nivel        0 = grupo principal; 1..9 = número de pontos do subgrupo; NULL acima de grupo
              pai          código do símbolo imediatamente acima
              subclasse, grupo   subclasse e grupo principal a que pertence
              ordem        posição no esquema (ordem de leitura do XML)
              titulo_en / titulo_pt          título sem as remissões
              remissoes_en / remissoes_pt    remissões do título ("... A01C 5/00")
              caminho_en / caminho_pt        títulos do grupo principal até o símbolo, separados por " > "
                                             (o título de um subgrupo só faz sentido com os títulos acima)
              indexacao    1 = símbolo de indexação (entryType="I"), 0 = classificação
              edicao       edições em que o símbolo foi criado/alterado
    nota      notas (kind="n") ligadas a um símbolo, nos dois idiomas
    guia      títulos-guia (kind="g": "Ploughs" cobrindo A01B 3/00 a A01B 17/00)
    busca     índice FTS5 sobre código, títulos e caminhos (para busca textual nos dois idiomas)

Uso:
    python revisao_llm/montar_ipc_sqlite.py --en EN_ipc_scheme_20260101.xml --pt PT_ipc_scheme_20260101.xml \
        --saida revisao_llm/ipc_20260101.sqlite
"""
from __future__ import annotations
import argparse, re, sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://www.wipo.int/classifications/ipc/masterfiles}"
TIPO = {"s": "secao", "c": "classe", "u": "subclasse", "m": "grupo"}
NIVEIS = set("123456789")


def formatar(mf: str) -> str:
    """'A61K0031496000' -> 'A61K 31/496'; 'A61K0031000000' -> 'A61K 31/00'; 'A01B', 'E01', 'A' ficam iguais."""
    if len(mf) < 14:
        return mf
    grupo = mf[4:8].lstrip("0") or "0"
    sub = mf[8:].rstrip("0")
    sub = sub.ljust(2, "0")
    return f"{mf[:4]} {grupo}/{sub}"


def _espacos(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def texto(el: ET.Element) -> str:
    """Texto de um elemento, com <sref>/<mref> convertidos em códigos formatados."""
    partes = [el.text or ""]
    for ch in el:
        tag = ch.tag.replace(NS, "")
        if tag == "sref":
            partes.append(formatar(ch.get("ref", "")))
        elif tag == "mref":
            partes.append(f"{formatar(ch.get('ref', ''))}-{formatar(ch.get('endRef', ''))}")
        else:
            partes.append(texto(ch))
        partes.append(ch.tail or "")
    return _espacos("".join(partes))


def titulo(entry: ET.Element) -> tuple[str, str]:
    """(título sem remissões, remissões) de um ipcEntry. As partes do título são unidas por '; '."""
    tit = entry.find(f"{NS}textBody/{NS}title")
    if tit is None:
        return "", ""
    partes, rems = [], []
    for tp in tit.findall(f"{NS}titlePart"):
        t = tp.find(f"{NS}text")
        if t is not None:
            partes.append(texto(t))
        for er in tp.findall(f"{NS}entryReference"):
            rems.append(texto(er))
    return "; ".join(p for p in partes if p), "; ".join(r for r in rems if r)


def nota(entry: ET.Element) -> str:
    """Texto de uma nota (kind='n'): parágrafos numerados e subnotas, um por linha."""
    linhas = []
    for i, par in enumerate(entry.iter(f"{NS}noteParagraph"), 1):
        t = par.find(f"{NS}text")
        if t is not None:
            linhas.append(f"({i}) {texto(t)}")
    return "\n".join(linhas)


def ler(xml: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Percorre o esquema e devolve (símbolos, notas, guias) na ordem do XML."""
    raiz = ET.parse(xml).getroot()
    simbolos, notas, guias = [], [], []

    def visitar(entry: ET.Element, pai: str | None, subclasse: str | None, grupo: str | None,
                caminho: list[str]) -> None:
        kind = entry.get("kind")
        mf = entry.get("symbol")
        if kind == "n":
            notas.append({"codigo": formatar(mf), "texto": nota(entry)})
            return
        if kind == "g":
            t, _ = titulo(entry)
            guias.append({"subclasse": subclasse, "inicio": formatar(mf),
                          "fim": formatar(entry.get("endSymbol", mf)), "titulo": t})
            return
        if kind in ("t", "i"):            # títulos de agrupamento de classes e índices das subclasses: fora
            return
        cod = formatar(mf)
        t, r = titulo(entry)
        if kind in TIPO:
            tipo, nivel = TIPO[kind], (0 if kind == "m" else None)
        elif kind in NIVEIS:
            tipo, nivel = "subgrupo", int(kind)
        else:
            raise ValueError(f"kind desconhecido: {kind} ({mf})")
        if kind == "u":
            subclasse = cod
        if kind == "m":
            grupo, caminho = cod, []
        cam = caminho + [t] if nivel is not None else []
        simbolos.append({
            "codigo": cod, "codigo_mf": mf, "tipo": tipo, "nivel": nivel, "pai": pai,
            "subclasse": subclasse if kind not in ("s", "c") else None,
            "grupo": grupo if nivel is not None else None,
            "titulo": t, "remissoes": r, "caminho": " > ".join(cam),
            "indexacao": int(entry.get("entryType") == "I"), "edicao": entry.get("edition"),
        })
        for ch in entry.findall(f"{NS}ipcEntry"):
            visitar(ch, cod, subclasse, grupo, cam)

    for secao in raiz.findall(f"{NS}ipcEntry"):
        visitar(secao, None, None, None, [])
    return simbolos, notas, guias


def montar(en: Path, pt: Path, saida: Path) -> None:
    s_en, n_en, g_en = ler(en)
    s_pt, n_pt, g_pt = ler(pt)
    assert [s["codigo_mf"] for s in s_en] == [s["codigo_mf"] for s in s_pt], "EN e PT com símbolos diferentes"
    assert len(n_en) == len(n_pt) and len(g_en) == len(g_pt), "EN e PT com notas/guias diferentes"

    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.unlink(missing_ok=True)
    db = sqlite3.connect(saida)
    db.executescript("""
    CREATE TABLE simbolo (
        codigo TEXT PRIMARY KEY, codigo_mf TEXT NOT NULL, tipo TEXT NOT NULL, nivel INTEGER, pai TEXT,
        subclasse TEXT, grupo TEXT, ordem INTEGER NOT NULL,
        titulo_en TEXT, titulo_pt TEXT, remissoes_en TEXT, remissoes_pt TEXT,
        caminho_en TEXT, caminho_pt TEXT, indexacao INTEGER NOT NULL, edicao TEXT);
    CREATE INDEX simbolo_pai ON simbolo(pai);
    CREATE INDEX simbolo_grupo ON simbolo(grupo, ordem);
    CREATE INDEX simbolo_subclasse ON simbolo(subclasse, ordem);
    CREATE TABLE nota (codigo TEXT NOT NULL, ordem INTEGER NOT NULL, texto_en TEXT, texto_pt TEXT);
    CREATE INDEX nota_codigo ON nota(codigo);
    CREATE TABLE guia (subclasse TEXT, inicio TEXT, fim TEXT, titulo_en TEXT, titulo_pt TEXT);
    CREATE TABLE meta (chave TEXT PRIMARY KEY, valor TEXT);
    CREATE VIRTUAL TABLE busca USING fts5(codigo UNINDEXED, titulo_pt, caminho_pt, titulo_en, caminho_en,
                                          tokenize='unicode61 remove_diacritics 2');
    """)
    linhas = [(e["codigo"], e["codigo_mf"], e["tipo"], e["nivel"], e["pai"], e["subclasse"], e["grupo"], i,
               e["titulo"], p["titulo"], e["remissoes"], p["remissoes"], e["caminho"], p["caminho"],
               e["indexacao"], e["edicao"]) for i, (e, p) in enumerate(zip(s_en, s_pt))]
    db.executemany("INSERT INTO simbolo VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", linhas)
    db.executemany("INSERT INTO nota VALUES (?,?,?,?)",
                   [(e["codigo"], i, e["texto"], p["texto"]) for i, (e, p) in enumerate(zip(n_en, n_pt))])
    db.executemany("INSERT INTO guia VALUES (?,?,?,?,?)",
                   [(e["subclasse"], e["inicio"], e["fim"], e["titulo"], p["titulo"]) for e, p in zip(g_en, g_pt)])
    db.execute("INSERT INTO busca SELECT codigo, titulo_pt, caminho_pt, titulo_en, caminho_en FROM simbolo")
    edicao = ET.parse(en).getroot().get("edition")
    db.executemany("INSERT INTO meta VALUES (?,?)", [("edicao", edicao), ("fonte_en", en.name), ("fonte_pt", pt.name)])
    db.commit()
    for tipo, n in db.execute("SELECT tipo, COUNT(*) FROM simbolo GROUP BY tipo ORDER BY MIN(ordem)"):
        print(f"{tipo:10s} {n:7d}")
    print("notas", db.execute("SELECT COUNT(*) FROM nota").fetchone()[0],
          "| guias", db.execute("SELECT COUNT(*) FROM guia").fetchone()[0], "| edição", edicao)
    db.execute("VACUUM")
    db.close()
    print(f"-> {saida} ({saida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--en", type=Path, required=True)
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--saida", type=Path, default=Path(__file__).parent / "ipc_20260101.sqlite")
    a = ap.parse_args()
    montar(a.en, a.pt, a.saida)
