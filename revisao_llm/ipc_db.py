"""Consulta ao banco da IPC (montado por montar_ipc_sqlite.py) para montar o contexto da LLM.

Exemplo:
    from revisao_llm.ipc_db import IPC
    ipc = IPC("revisao_llm/ipc_20260101.sqlite")
    ipc.normalizar("A01B1/00")             # 'A01B 1/00'
    print(ipc.descrever_subclasse("A61K"))  # título + notas
    print(ipc.arvore("A61K 31/00", max_nivel=2))
    ipc.buscar("piperazina", grupo="A61K 31/00")
"""
from __future__ import annotations
import re, sqlite3
from pathlib import Path

_PADRAO = re.compile(r"^\s*([A-H])(\d{2})([A-Z])\s*0*(\d{1,4})\s*/\s*(\d{2,6})\s*$")
_MF = re.compile(r"^([A-H]\d{2}[A-Z])(\d{4})(\d{6})$")


class IPC:
    def __init__(self, caminho: str | Path = Path(__file__).parent / "ipc_20260101.sqlite", idioma: str = "pt"):
        assert idioma in ("pt", "en")
        self.db = sqlite3.connect(f"file:{caminho}?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        self.idioma = idioma

    # ------------------------------------------------------------------ códigos
    @staticmethod
    def normalizar(codigo: str) -> str:
        """Aceita 'A01B1/00', 'A01B 1/00', 'A01B0001000000', 'a61k 31/496' e devolve o formato do banco."""
        c = codigo.strip().upper()
        m = _MF.match(c)
        if m:
            sub = m.group(3).rstrip("0").ljust(2, "0")
            return f"{m.group(1)} {int(m.group(2))}/{sub}"
        m = _PADRAO.match(c)
        if m:
            return f"{m.group(1)}{m.group(2)}{m.group(3)} {int(m.group(4))}/{m.group(5)}"
        return re.sub(r"\s+", "", c)          # seção, classe ou subclasse

    def existe(self, codigo: str) -> bool:
        return self.db.execute("SELECT 1 FROM simbolo WHERE codigo=?", (self.normalizar(codigo),)).fetchone() is not None

    def simbolo(self, codigo: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM simbolo WHERE codigo=?", (self.normalizar(codigo),)).fetchone()

    # ------------------------------------------------------------------ textos
    def titulo(self, codigo: str, remissoes: bool = False) -> str:
        s = self.simbolo(codigo)
        if s is None:
            return ""
        t = s[f"titulo_{self.idioma}"]
        r = s[f"remissoes_{self.idioma}"]
        return f"{t} ({r})" if remissoes and r else t

    def caminho(self, codigo: str) -> str:
        """Títulos do grupo principal até o símbolo ('... > ... > ...'); para subclasse/classe, só o título."""
        s = self.simbolo(codigo)
        if s is None:
            return ""
        return s[f"caminho_{self.idioma}"] or s[f"titulo_{self.idioma}"]

    def notas(self, codigo: str) -> list[str]:
        col = f"texto_{self.idioma}"
        return [r[col] for r in self.db.execute(f"SELECT {col} FROM nota WHERE codigo=? ORDER BY ordem",
                                                (self.normalizar(codigo),))]

    def descrever_subclasse(self, subclasse: str, com_notas: bool = True, max_notas_chars: int = 1500) -> str:
        sc = self.normalizar(subclasse)
        linhas = [f"{sc} — {self.titulo(sc, remissoes=True)}"]
        if com_notas:
            n = "\n".join(self.notas(sc))
            if n:
                linhas.append("  Notas: " + (n[:max_notas_chars] + " [...]" if len(n) > max_notas_chars else n))
        return "\n".join(linhas)

    def descrever_grupo(self, grupo: str, com_notas: bool = True, max_notas_chars: int = 800) -> str:
        g = self.normalizar(grupo)
        linhas = [f"{g} — {self.titulo(g, remissoes=True)}"]
        if com_notas:
            n = "\n".join(self.notas(g))
            if n:
                linhas.append("  Notas: " + (n[:max_notas_chars] + " [...]" if len(n) > max_notas_chars else n))
        return "\n".join(linhas)

    # ------------------------------------------------------------------ hierarquia
    def grupos_da_subclasse(self, subclasse: str, incluir_indexacao: bool = False) -> list[str]:
        q = "SELECT codigo FROM simbolo WHERE subclasse=? AND tipo='grupo'"
        q += "" if incluir_indexacao else " AND indexacao=0"
        return [r[0] for r in self.db.execute(q + " ORDER BY ordem", (self.normalizar(subclasse),))]

    def subgrupos(self, grupo: str, max_nivel: int | None = None) -> list[sqlite3.Row]:
        """Subgrupos de um grupo principal, na ordem do esquema (com nível de pontos)."""
        q = "SELECT * FROM simbolo WHERE grupo=? AND tipo='subgrupo'"
        args: list = [self.normalizar(grupo)]
        if max_nivel is not None:
            q += " AND nivel<=?"; args.append(max_nivel)
        return list(self.db.execute(q + " ORDER BY ordem", args))

    def arvore(self, grupo: str, max_nivel: int | None = None, somente: set[str] | None = None,
               remissoes: bool = False) -> str:
        """Texto do grupo e seus subgrupos, com a hierarquia em pontos, como no esquema impresso:

            A61K 31/00  Preparações medicinais contendo ingredientes ativos orgânicos
            A61K 31/01  . Hidrocarbonetos
            A61K 31/015 . . carbocíclicos

        `somente`: se dado, mostra só esses subgrupos e os seus ancestrais (para grupos muito grandes)."""
        g = self.normalizar(grupo)
        linhas = [f"{g}  {self.titulo(g, remissoes)}"]
        subs = self.subgrupos(g, max_nivel)
        if somente is not None:
            manter = set()
            pais = {s["codigo"]: s["pai"] for s in self.subgrupos(g)}
            for c in map(self.normalizar, somente):
                while c in pais:
                    manter.add(c); c = pais[c]
            subs = [s for s in subs if s["codigo"] in manter]
        for s in subs:
            t = s[f"titulo_{self.idioma}"]
            r = s[f"remissoes_{self.idioma}"]
            linhas.append(f"{s['codigo']}  {'. ' * s['nivel']}{t}" + (f" ({r})" if remissoes and r else ""))
        return "\n".join(linhas)

    def ancestrais(self, codigo: str) -> list[str]:
        """Do símbolo até a seção: ['A61K 31/496', 'A61K 31/495', ..., 'A61K 31/00', 'A61K', 'A61', 'A']."""
        c, saida = self.normalizar(codigo), []
        while c:
            s = self.simbolo(c)
            if s is None:
                break
            saida.append(c); c = s["pai"]
        return saida

    # ------------------------------------------------------------------ busca textual
    def buscar(self, consulta: str, grupo: str | None = None, subclasse: str | None = None,
               limite: int = 20) -> list[tuple[str, str]]:
        """Busca FTS5 (sem acento, PT e EN) nos títulos e caminhos; pode restringir a um grupo ou subclasse."""
        termos = " OR ".join(f'"{t}"' for t in re.findall(r"\w+", consulta) if len(t) > 2)
        if not termos:
            return []
        q = ("SELECT s.codigo, s.titulo_{i} FROM busca b JOIN simbolo s ON s.codigo=b.codigo "
             "WHERE busca MATCH ?").format(i=self.idioma)
        args: list = [termos]
        if grupo:
            q += " AND s.grupo=?"; args.append(self.normalizar(grupo))
        if subclasse:
            q += " AND s.subclasse=?"; args.append(self.normalizar(subclasse))
        q += " ORDER BY bm25(busca) LIMIT ?"; args.append(limite)
        return [(r[0], r[1]) for r in self.db.execute(q, args)]
