"""Bloc 10b (D27): base de dades SQLite de la plataforma.

El simulador escriu les transaccions que arriben a la taula entrada (només en directe), el servei
de processament hi llegeix cada lot i hi desa les puntuacions, les alertes i les seves raons, i el
quadre de comandament només llegeix. El mode WAL permet llegir mentre el servei escriu.
"""

import sqlite3
from pathlib import Path

ETAPES = (
    "variables",
    "e4_puntuacio",
    "gnn_preparacio",
    "gnn_puntuacio",
    "combinacio",
    "calibratge",
    "regles",
    "explicacio",
    "emmagatzematge",
    "actualitzacio",
)

ESQUEMA = f"""
CREATE TABLE execucio(clau TEXT PRIMARY KEY, valor TEXT);
CREATE TABLE entrada(id_transaccio INTEGER PRIMARY KEY, lot INTEGER, timestamp TEXT,
  compte_origen TEXT,
  compte_desti TEXT, amount_paid REAL, payment_currency TEXT, payment_format TEXT,
  import_pagat_usd REAL, import_rebut_usd REAL, log_import REAL, mateix_banc INTEGER,
  moneda_diferent INTEGER, autobucle INTEGER);
CREATE INDEX entrada_lot ON entrada(lot);
CREATE TABLE lots(lot INTEGER PRIMARY KEY, rellotge TEXT, files INTEGER, puntuades INTEGER,
  {", ".join(f"t_{e} REAL" for e in ETAPES)}, t_total REAL, espera_s REAL);
CREATE TABLE puntuades(id INTEGER PRIMARY KEY, lot INTEGER, ts TEXT, origen TEXT, desti TEXT,
  import_usd REAL, format TEXT, p_e4 REAL, p_e6 REAL, z_comb REAL, p_comb REAL,
  alerta_comb INTEGER, alerta_e4 INTEGER, alerta_e6 INTEGER, alerta_regles INTEGER,
  punts_regles REAL, patro TEXT, espera_s REAL);
CREATE INDEX puntuades_lot ON puntuades(lot);
CREATE TABLE alertes(id_alerta INTEGER PRIMARY KEY, id INTEGER, lot INTEGER, model TEXT,
  puntuacio REAL, probabilitat REAL, patro TEXT, etiqueta INTEGER, tipologia TEXT);
CREATE INDEX alertes_model ON alertes(model, lot);
CREATE TABLE raons(id_alerta INTEGER, rang INTEGER, tipus TEXT, element TEXT, descripcio TEXT,
  valor REAL, contribucio REAL);
CREATE INDEX raons_alerta ON raons(id_alerta);
CREATE TABLE regles_activades(id INTEGER, regla TEXT);
CREATE TABLE patrons(patro TEXT PRIMARY KEY, tipologia TEXT, format TEXT, repeticio INTEGER,
  potes INTEGER, inici TEXT, alertes_e4 INTEGER, alertes_e6 INTEGER, alertes_comb INTEGER,
  detectat_e4 INTEGER, detectat_e6 INTEGER, detectat_comb INTEGER, coherent_e4 INTEGER,
  coherent_comb INTEGER, primera_rao TEXT);
"""


def obre(ruta: Path) -> sqlite3.Connection:
    """Base de dades nova (esborra l'anterior) en mode WAL."""
    for sufix in ("", "-wal", "-shm"):
        f = Path(str(ruta) + sufix)
        if f.exists():
            f.unlink()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ruta), check_same_thread=False, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(ESQUEMA)
    return con


def connecta(ruta: Path) -> sqlite3.Connection:
    """Connexió d'escriptura a una base de dades existent (el simulador)."""
    con = sqlite3.connect(str(ruta), check_same_thread=False, timeout=30)
    con.execute("PRAGMA synchronous=NORMAL")
    return con


def lectura(ruta: Path) -> sqlite3.Connection:
    """Connexió només de lectura (el quadre de comandament)."""
    return sqlite3.connect(f"file:{ruta}?mode=ro", uri=True, check_same_thread=False)


def desa_valor(con: sqlite3.Connection, clau: str, valor) -> None:
    con.execute("INSERT OR REPLACE INTO execucio VALUES (?, ?)", (clau, str(valor)))


def valor(con: sqlite3.Connection, clau: str, defecte=None):
    fila = con.execute("SELECT valor FROM execucio WHERE clau = ?", (clau,)).fetchone()
    return defecte if fila is None else fila[0]
