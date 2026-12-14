"""Bloc 3a: variables mínimes (F-mini) per a l'experiment d'ablació de particions.

Grup 1: variables de la pròpia transacció, sense el dia de la setmana (exclòs al protocol).
Grup 2 (mínim): transaccions sortints i entrants del compte d'origen i del de destí en [t - W, t)
amb W d'una hora i de 24 hores; la finestra exclou la transacció actual i les del mateix minut.
El Bloc 4 amplia aquests grups; la definició de les variables comunes és la mateixa.

L'ordre de les columnes és el del projecte antic, perquè XGBoost mostreja columnes
(colsample_bytree) i un ordre diferent canviaria els models.
"""

import math

import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_DADES_PROCESSADES

registre = missatges.obte(__name__)

RUTA_VARIABLES_MINIMES = RUTA_DADES_PROCESSADES / "variables_minimes.parquet"
FINESTRES = ["1h", "24h"]
ORDRE_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
ORDRE_MONEDES = [
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
]
VARIABLES_TRANSACCIO = [
    "g1_log_import",
    "g1_format",
    "g1_moneda_pagada",
    "g1_moneda_diferent",
    "g1_mateix_banc",
    "g1_autobucle",
    "g1_hora_sin",
    "g1_hora_cos",
]
ROLS = {"origen": 0, "desti": 1}
TEXT_ROL = {"origen": "d'origen", "desti": "de destí"}
SENTITS = {"sortides": "es_sortida", "entrades": "es_entrada"}
VARIABLES_HISTORIAL = [
    f"g2_{rol}_{sentit}_{finestra}" for finestra in FINESTRES for rol in ROLS for sentit in SENTITS
]
VARIABLES = VARIABLES_TRANSACCIO + VARIABLES_HISTORIAL
ETIQUETES = {
    "g1_log_import": "Import en dòlars (log10)",
    "g1_format": "Format de pagament",
    "g1_moneda_pagada": "Moneda pagada",
    "g1_moneda_diferent": "Moneda pagada diferent de la rebuda",
    "g1_mateix_banc": "Origen i destí al mateix banc",
    "g1_autobucle": "Origen igual al destí",
    "g1_hora_sin": "Hora del dia (sinus)",
    "g1_hora_cos": "Hora del dia (cosinus)",
    **{
        f"g2_{rol}_{sentit}_{finestra}": (
            f"{sentit.capitalize()} del compte {TEXT_ROL[rol]} ({finestra})"
        )
        for finestra in FINESTRES
        for rol in ROLS
        for sentit in SENTITS
    },
}


def transaccionals(taula: pl.DataFrame) -> pl.DataFrame:
    """Grup 1: codis de format i de moneda, indicadors i hora del dia en forma circular."""
    angle = (pl.col("timestamp").dt.hour() + pl.col("timestamp").dt.minute() / 60.0) * (
        2.0 * math.pi / 24.0
    )
    formats = {nom: i for i, nom in enumerate(ORDRE_FORMATS)}
    monedes = {nom: i for i, nom in enumerate(ORDRE_MONEDES)}
    return taula.select(
        "id_transaccio",
        pl.col("log_import").cast(pl.Float32).alias("g1_log_import"),
        pl.col("payment_format")
        .replace_strict(formats, return_dtype=pl.Int8)
        .cast(pl.Float32)
        .alias("g1_format"),
        pl.col("payment_currency")
        .replace_strict(monedes, return_dtype=pl.Int8)
        .cast(pl.Float32)
        .alias("g1_moneda_pagada"),
        pl.col("moneda_diferent").cast(pl.Float32).alias("g1_moneda_diferent"),
        pl.col("mateix_banc").cast(pl.Float32).alias("g1_mateix_banc"),
        pl.col("autobucle").cast(pl.Float32).alias("g1_autobucle"),
        angle.sin().cast(pl.Float32).alias("g1_hora_sin"),
        angle.cos().cast(pl.Float32).alias("g1_hora_cos"),
    )


def esdeveniments(taula: pl.DataFrame) -> pl.DataFrame:
    """Dues files per transacció: una per al compte d'origen (sortida) i una per al de destí."""
    blocs = [
        taula.select(
            "id_transaccio",
            "timestamp",
            pl.col(columna).alias("compte"),
            pl.lit(1 - codi, dtype=pl.Int32).alias("es_sortida"),
            pl.lit(codi, dtype=pl.Int8).alias("rol"),
        )
        for columna, codi in (("compte_origen", 0), ("compte_desti", 1))
    ]
    return (
        pl.concat(blocs)
        .sort(["timestamp", "id_transaccio", "rol"])
        .with_columns((1 - pl.col("es_sortida")).alias("es_entrada"))
    )


def historial(taula: pl.DataFrame) -> pl.DataFrame:
    """Grup 2 mínim: recomptes estrictes en [t - W, t) per compte, sense el mateix minut."""
    expressions = [
        pl.col(columna)
        .rolling_sum_by("timestamp", finestra, closed="left")
        .over("compte")
        .fill_null(0)
        .cast(pl.Float32)
        .alias(f"{sentit}_{finestra}")
        for finestra in FINESTRES
        for sentit, columna in SENTITS.items()
    ]
    recomptes = esdeveniments(taula).with_columns(expressions)
    noms = [f"{sentit}_{finestra}" for finestra in FINESTRES for sentit in SENTITS]
    parts = [
        recomptes.filter(pl.col("rol") == codi).select(
            "id_transaccio", *[pl.col(n).alias(f"g2_{rol}_{n}") for n in noms]
        )
        for rol, codi in ROLS.items()
    ]
    return parts[0].join(parts[1], on="id_transaccio", how="inner")


def construeix(taula: pl.DataFrame) -> pl.DataFrame:
    """Taula de variables mínimes, una fila per transacció i en l'ordre de les columnes antic."""
    resultat = transaccionals(taula).join(historial(taula), on="id_transaccio", how="left")
    return resultat.select("id_transaccio", *VARIABLES).sort("id_transaccio")


def variables_minimes(arguments: list[str]) -> int:
    """Tasca «bloc3 variables-minimes»."""
    from tfm_aml.eda.comu import carrega_taula

    resultat = construeix(carrega_taula())
    nuls = int(resultat.null_count().sum_horizontal().item())
    if nuls:
        raise SystemExit(f"Les variables mínimes tenen {nuls} valors nuls.")
    RUTA_VARIABLES_MINIMES.parent.mkdir(parents=True, exist_ok=True)
    resultat.write_parquet(RUTA_VARIABLES_MINIMES)
    registre.info(f"Variables mínimes: {resultat.height} files i {len(VARIABLES)} variables")
    registre.info(f"Escrit: {RUTA_VARIABLES_MINIMES}")
    return 0
