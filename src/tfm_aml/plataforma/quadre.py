"""Bloc 10b (D27): quadre de comandament de l'analista.

El quadre és una pàgina web que llegeix la base de dades de la plataforma. En directe, el servidor
local (http.server) respon a /api/estat i /api/alerta i la pàgina hi torna a preguntar cada segon,
de manera que es refresca sola a mesura que el servei processa lots nous. També es pot desar una
còpia estàtica (un sol fitxer HTML amb les dades a dins) d'una execució acabada.

Mentre la simulació corre, el quadre no mostra cap etiqueta. Quan acaba, hi apareix l'avaluació
retrospectiva (precisió, recall, patrons injectats i regles de D27).
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from tfm_aml.plataforma import bd
from tfm_aml.plataforma.especificacio import SERVIT

MODELS = (SERVIT, "e4_s6", "e6", "regles")
NOMS_MODEL = {
    SERVIT: "comb_s6_e6 (servit)",
    "e4_s6": "e4_s6",
    "e6": "E6",
    "regles": "regles E0",
}
HORES_GRAFIC = 48
LOTS_LATENCIA = 200


class Control:
    """Velocitat i pausa de la simulació, compartides entre el servidor i el simulador."""

    def __init__(self, velocitat: float):
        self.bloqueig = threading.Lock()
        self.velocitat = float(velocitat)
        self.pausa = False
        self.atura = False

    def aplica(self, accio: str, valor=None) -> None:
        with self.bloqueig:
            if accio == "pausa":
                self.pausa = True
            elif accio == "continua":
                self.pausa = False
            elif accio == "velocitat" and valor is not None:
                self.velocitat = max(0.1, min(float(valor), 3600.0))

    def estat(self) -> dict:
        with self.bloqueig:
            return {"velocitat": self.velocitat, "pausa": self.pausa}


# Consultes


def percentil(v, q) -> float:
    return float(np.percentile(v, q)) if len(v) else float("nan")


def per_hora(con, model: str) -> list:
    files = con.execute(
        "SELECT (lot / 3600) * 3600 AS h, COUNT(*) FROM alertes WHERE model = ? GROUP BY h",
        (model,),
    ).fetchall()
    limits = con.execute("SELECT MIN(lot), MAX(lot) FROM lots").fetchone()
    if limits[0] is None:
        return []
    comptes = dict(files)
    final = (limits[1] // 3600) * 3600
    inici = max((limits[0] // 3600) * 3600, final - (HORES_GRAFIC - 1) * 3600)
    return [
        {"hora": time.strftime("%Y-%m-%d %H:00", time.gmtime(h)), "alertes": comptes.get(h, 0)}
        for h in range(inici, final + 1, 3600)
    ]


def latencia_recent(con) -> dict:
    noms = [f"t_{e}" for e in bd.ETAPES]
    files = con.execute(
        f"SELECT {', '.join(noms)}, t_total, espera_s FROM lots ORDER BY lot DESC LIMIT ?",
        (LOTS_LATENCIA,),
    ).fetchall()
    if not files:
        return {}
    m = np.array(files, dtype=np.float64)
    etapes = {
        e: {"p50": percentil(m[:, i] * 1000, 50), "p95": percentil(m[:, i] * 1000, 95)}
        for i, e in enumerate(bd.ETAPES)
    }
    return {
        "etapes_ms": etapes,
        "lot_p50_ms": percentil(m[:, -2] * 1000, 50),
        "lot_p95_ms": percentil(m[:, -2] * 1000, 95),
        "espera_mitjana_s": float(np.mean(m[:, -1])),
    }


def cua(con, limit: int = 40, model: str = SERVIT) -> list:
    files = con.execute(
        "SELECT a.id_alerta, a.lot, a.puntuacio, a.probabilitat, a.etiqueta, a.tipologia, "
        "a.patro, p.ts, p.origen, p.desti, p.import_usd, p.format, "
        "(SELECT descripcio FROM raons r WHERE r.id_alerta = a.id_alerta AND "
        "r.tipus != 'condicio' ORDER BY r.rang LIMIT 1) "
        "FROM alertes a JOIN puntuades p ON p.id = a.id WHERE a.model = ? "
        "ORDER BY a.lot DESC, a.puntuacio DESC LIMIT ?",
        (model, limit),
    ).fetchall()
    claus = (
        "id",
        "lot",
        "puntuacio",
        "probabilitat",
        "etiqueta",
        "tipologia",
        "patro",
        "hora",
        "origen",
        "desti",
        "import_usd",
        "format",
        "motiu",
    )
    return [dict(zip(claus, f, strict=True)) for f in files]


def comptes(con, limit: int = 10) -> list:
    files = con.execute(
        "SELECT compte, COUNT(*), MAX(prob), SUM(import) FROM ("
        "SELECT p.origen AS compte, a.probabilitat AS prob, p.import_usd AS import FROM alertes a "
        "JOIN puntuades p ON p.id = a.id WHERE a.model = ? UNION ALL "
        "SELECT p.desti, a.probabilitat, p.import_usd FROM alertes a "
        "JOIN puntuades p ON p.id = a.id WHERE a.model = ?) "
        "GROUP BY compte ORDER BY 2 DESC, 3 DESC LIMIT ?",
        (SERVIT, SERVIT, limit),
    ).fetchall()
    return [
        {"compte": c, "alertes": n, "probabilitat_maxima": p, "import_usd": s}
        for c, n, p, s in files
    ]


def estat(con, control=None) -> dict:
    """Tot el que mostra el quadre, a partir de la base de dades."""
    fase = bd.valor(con, "fase", "preparant")
    lots = con.execute("SELECT MIN(lot), MAX(lot), COUNT(*) FROM lots").fetchone()
    n = con.execute("SELECT COUNT(*) FROM puntuades").fetchone()[0]
    per_model = dict(con.execute("SELECT model, COUNT(*) FROM alertes GROUP BY model").fetchall())
    dies = ((lots[1] - lots[0] + 60) / 86400) if lots[0] is not None else 0.0
    alertes = per_model.get(SERVIT, 0)
    sortida = {
        "fase": fase,
        "progres": float(bd.valor(con, "progres", 0)),
        "rellotge": (
            time.strftime("%Y-%m-%d %H:%M", time.gmtime(lots[1])) if lots[1] is not None else ""
        ),
        "inici_prova": bd.valor(con, "inici_prova", ""),
        "final_prova": bd.valor(con, "final_prova", ""),
        "lot_produit": bd.valor(con, "lot_produit"),
        "lot_processat": lots[1],
        "transaccions": n,
        "alertes": alertes,
        "alertes_dia": alertes / dies if dies > 0 else 0.0,
        "us_capacitat": (alertes / dies) / 240 if dies > 0 else 0.0,
        "models": [
            {"model": m, "nom": NOMS_MODEL[m], "alertes": per_model.get(m, 0)} for m in MODELS
        ],
        "per_hora": per_hora(con, SERVIT),
        "latencia": latencia_recent(con),
        "cua": cua(con),
        "comptes": comptes(con),
        "control": control.estat() if control is not None else None,
    }
    if fase == "acabat":
        avaluacio = bd.valor(con, "avaluacio")
        sortida["avaluacio"] = json.loads(avaluacio) if avaluacio else None
        sortida["patrons"] = [
            dict(
                zip(
                    (
                        "patro",
                        "tipologia",
                        "format",
                        "potes",
                        "alertes_e4",
                        "alertes_e6",
                        "alertes_comb",
                        "primera_rao",
                    ),
                    f,
                    strict=True,
                )
            )
            for f in con.execute(
                "SELECT patro, tipologia, format, potes, alertes_e4, alertes_e6, alertes_comb, "
                "primera_rao FROM patrons ORDER BY patro"
            ).fetchall()
        ]
    else:
        for a in sortida["cua"]:
            a["etiqueta"] = None
            a["tipologia"] = None
    return sortida


def detall(con, id_alerta: int) -> dict:
    fila = con.execute(
        "SELECT a.id_alerta, a.model, a.puntuacio, a.probabilitat, a.etiqueta, a.tipologia, "
        "a.patro, p.ts, p.origen, p.desti, p.import_usd, p.format, p.p_e4, p.p_e6, p.z_comb "
        "FROM alertes a JOIN puntuades p ON p.id = a.id WHERE a.id_alerta = ?",
        (id_alerta,),
    ).fetchone()
    if fila is None:
        return {}
    claus = (
        "id",
        "model",
        "puntuacio",
        "probabilitat",
        "etiqueta",
        "tipologia",
        "patro",
        "hora",
        "origen",
        "desti",
        "import_usd",
        "format",
        "p_e4",
        "p_e6",
        "z_comb",
    )
    d = dict(zip(claus, fila, strict=True))
    if bd.valor(con, "fase") != "acabat":
        d["etiqueta"], d["tipologia"] = None, None
    d["raons"] = [
        dict(zip(("tipus", "element", "descripcio", "contribucio"), r, strict=True))
        for r in con.execute(
            "SELECT tipus, element, descripcio, contribucio FROM raons WHERE id_alerta = ? "
            "ORDER BY rang",
            (id_alerta,),
        ).fetchall()
    ]
    return d


# Servidor


def servidor(ruta_bd: Path, port: int, control=None) -> ThreadingHTTPServer:
    """Servidor local del quadre (en un fil a part)."""

    class Gestor(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def respon(self, cos: bytes, tipus: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", tipus)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(cos)

        def json(self, dades) -> None:
            self.respon(json.dumps(dades, default=float).encode("utf-8"), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.respon(pagina().encode("utf-8"), "text/html; charset=utf-8")
            con = bd.lectura(ruta_bd)
            try:
                if url.path == "/api/estat":
                    return self.json(estat(con, control))
                if url.path == "/api/alerta":
                    return self.json(detall(con, int(parse_qs(url.query)["id"][0])))
            finally:
                con.close()
            self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/control" or control is None:
                return self.send_error(404)
            mida = int(self.headers.get("Content-Length", 0))
            ordre = json.loads(self.rfile.read(mida) or b"{}")
            control.aplica(ordre.get("accio", ""), ordre.get("valor"))
            self.json(control.estat())

    s = ThreadingHTTPServer(("127.0.0.1", port), Gestor)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def desa_estatic(ruta_bd: Path, ruta_html: Path) -> None:
    """Còpia del quadre en un sol fitxer HTML, amb l'estat i el detall de les alertes a dins."""
    con = bd.lectura(ruta_bd)
    try:
        e = estat(con)
        ids = [
            f[0]
            for f in con.execute(
                "SELECT id_alerta FROM alertes WHERE model = ? ORDER BY puntuacio DESC",
                (SERVIT,),
            ).fetchall()
        ]
        e["cua"] = cua(con, limit=len(ids))
        detalls = {str(i): detall(con, i) for i in ids}
    finally:
        con.close()
    dades = json.dumps({"estat": e, "detalls": detalls}, default=float).replace("</", "<\\/")
    html = pagina().replace("/*DADES*/null", dades)
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    ruta_html.write_text(html, encoding="utf-8")


def quadre(arguments: list[str]) -> int:
    """Tasca «bloc10 quadre»: serveix el quadre d'una execució ja feta."""
    import argparse
    import webbrowser

    from tfm_aml.plataforma.especificacio import RUTA_PAQUET

    lector = argparse.ArgumentParser(prog="bloc10 quadre")
    lector.add_argument("--execucio", default="sistema", choices=["sistema", "directe"])
    lector.add_argument("--port", type=int, default=8050)
    opcions = lector.parse_args(arguments)
    ruta = RUTA_PAQUET / f"{opcions.execucio}.sqlite"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: executa abans «bloc10 {opcions.execucio}».")
    s = servidor(ruta, opcions.port)
    adreca = f"http://localhost:{opcions.port}"
    print(f"Quadre a {adreca} (Ctrl+C per aturar)")
    webbrowser.open(adreca)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.shutdown()
    return 0


def pagina() -> str:
    from tfm_aml.plataforma.pagina import HTML

    return HTML
