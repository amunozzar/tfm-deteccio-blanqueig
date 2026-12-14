"""Bloc 4a: grup 1, variables de la pròpia transacció.

Cada variable és una expressió de polars que només llegeix columnes de la mateixa fila: no depèn
d'altres files, de l'ordre ni de cap etiqueta. La definició és única per a l'entrenament i el
servei. El dia de la setmana queda fora (protocol, secció variables). Les vuit primeres variables
són les mateixes que les variables mínimes (F-mini) del Bloc 3a.
"""

import math

import polars as pl

from tfm_aml.variables.minimes import ORDRE_FORMATS, ORDRE_MONEDES

# Columnes d'entrada (i cap altra): la comprovació estàtica de fuites ho fa servir com a esquema.
COLUMNES_ENTRADA = [
    "id_transaccio",
    "timestamp",
    "payment_format",
    "payment_currency",
    "moneda_diferent",
    "mateix_banc",
    "autobucle",
    "log_import",
    "amount_paid",
    "import_pagat_usd",
    "import_rebut_usd",
]
GRUP1_BASE = [
    "g1_log_import",
    "g1_format",
    "g1_moneda_pagada",
    "g1_moneda_diferent",
    "g1_mateix_banc",
    "g1_autobucle",
    "g1_hora_sin",
    "g1_hora_cos",
]
GRUP1_ADDICIONALS = ["g1_import_rodo", "g1_log_diferencia_import"]
GRUP1 = GRUP1_BASE + GRUP1_ADDICIONALS
ETIQUETES = {
    "g1_import_rodo": "Import múltiple de 100 en la moneda de pagament",
    "g1_log_diferencia_import": "Diferència entre l'import rebut i el pagat (log10, en dòlars)",
}


def codi(columna: str, ordre: list[str]) -> pl.Expr:
    correspondencia = {nom: i for i, nom in enumerate(ordre)}
    return (
        pl.col(columna)
        .replace_strict(correspondencia, default=-1, return_dtype=pl.Int8)
        .cast(pl.Float32)
    )


def angle_hora() -> pl.Expr:
    return (pl.col("timestamp").dt.hour() + pl.col("timestamp").dt.minute() / 60.0) * (
        2.0 * math.pi / 24.0
    )


def expressions() -> dict[str, pl.Expr]:
    """Nom de cada variable i la seva expressió (totes llegeixen només COLUMNES_ENTRADA)."""
    centims = (pl.col("amount_paid") * 100.0).round().cast(pl.Int64)
    tots_dos_positius = (pl.col("import_pagat_usd") > 0) & (pl.col("import_rebut_usd") > 0)
    return {
        "g1_log_import": pl.col("log_import").cast(pl.Float32),
        "g1_format": codi("payment_format", ORDRE_FORMATS),
        "g1_moneda_pagada": codi("payment_currency", ORDRE_MONEDES),
        "g1_moneda_diferent": pl.col("moneda_diferent").cast(pl.Float32),
        "g1_mateix_banc": pl.col("mateix_banc").cast(pl.Float32),
        "g1_autobucle": pl.col("autobucle").cast(pl.Float32),
        "g1_hora_sin": angle_hora().sin().cast(pl.Float32),
        "g1_hora_cos": angle_hora().cos().cast(pl.Float32),
        # Import múltiple de 100 unitats de la moneda de pagament (indicador clàssic d'import rodó).
        "g1_import_rodo": ((centims % 10000) == 0).cast(pl.Float32),
        # log10 del quocient entre l'import rebut i el pagat en dòlars (0 si algun no és positiu).
        "g1_log_diferencia_import": pl.when(tots_dos_positius)
        .then((pl.col("import_rebut_usd") / pl.col("import_pagat_usd")).log10())
        .otherwise(0.0)
        .cast(pl.Float32),
    }


def transaccionals(taula: pl.DataFrame, noms=None) -> pl.DataFrame:
    """id_transaccio i les variables del grup 1 (per defecte, totes)."""
    totes = expressions()
    noms = list(GRUP1 if noms is None else noms)
    return taula.select("id_transaccio", *[totes[n].alias(n) for n in noms])
