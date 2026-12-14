"""Bloc 2, C6: línia base de regles simples, esborrany d'E0.

Els llindars es fixen només amb l'entrenament i les regles s'avaluen a l'entrenament i a la
validació; la prova no es toca. La versió definitiva d'E0 és la del Bloc 5 (entrada D10).
"""

from datetime import timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from tfm_aml.eda.comu import carrega_taula, desa_csv, desa_json, entrenament, informa

SECCIO = "regles"
REGLES = [
    "r1_import_alt",
    "r2_estructuracio",
    "r3_velocitat_sortida",
    "r4_velocitat_entrada",
    "r5_format_risc",
]
FRANJA_ESTRUCTURACIO = [9000.0, 10000.0]
LLAVOR_COMPROVACIO = 42
MOSTRA_COMPROVACIO = 30


def afegeix_velocitat(taula: pl.DataFrame) -> pl.DataFrame:
    """Transaccions del compte en [t - 24 h, t): exclou la pròpia i les del mateix minut."""
    taula = taula.sort("id_transaccio").with_columns(pl.lit(1).alias("u"))
    finestra = pl.col("u").rolling_sum_by("timestamp", "24h", closed="left")
    return taula.with_columns(
        finestra.over("compte_origen").fill_null(0).alias("n_sortints_24h"),
        finestra.over("compte_desti").fill_null(0).alias("n_entrants_24h"),
    ).drop("u")


def comprova_finestres(taula: pl.DataFrame) -> None:
    """Recompta per força bruta les finestres de 30 transaccions a l'atzar."""
    generador = np.random.default_rng(LLAVOR_COMPROVACIO)
    for index in generador.choice(taula.height, MOSTRA_COMPROVACIO, replace=False):
        fila = taula.row(int(index), named=True)
        finestra = (pl.col("timestamp") >= fila["timestamp"] - timedelta(hours=24)) & (
            pl.col("timestamp") < fila["timestamp"]
        )
        sortints = taula.filter(
            finestra & (pl.col("compte_origen") == fila["compte_origen"])
        ).height
        entrants = taula.filter(finestra & (pl.col("compte_desti") == fila["compte_desti"])).height
        if sortints != fila["n_sortints_24h"] or entrants != fila["n_entrants_24h"]:
            raise SystemExit(f"Finestra incorrecta a la transacció {fila['id_transaccio']}")
    informa(
        f"[OK] Finestres de 24 h comprovades per força bruta ({MOSTRA_COMPROVACIO} transaccions)"
    )


def llindars(transaccions: pl.DataFrame) -> dict:
    """Llindars de les regles calculats només amb l'entrenament."""
    base = float(transaccions["is_laundering"].mean())
    per_format = transaccions.group_by("payment_format").agg(
        pl.col("is_laundering").mean().alias("p")
    )
    formats_risc = sorted(per_format.filter(pl.col("p") / base >= 2.0)["payment_format"].to_list())
    return {
        "r1_import_usd_p995": float(transaccions["import_pagat_usd"].quantile(0.995)),
        "r2_franja_usd": FRANJA_ESTRUCTURACIO,
        "r3_n_sortints_24h_p995": float(transaccions["n_sortints_24h"].quantile(0.995)),
        "r4_n_entrants_24h_p995": float(transaccions["n_entrants_24h"].quantile(0.995)),
        "r5_formats_risc": formats_risc,
    }


def aplica_regles(taula: pl.DataFrame, llindar: dict) -> pl.DataFrame:
    franja = (pl.col("import_pagat_usd") >= FRANJA_ESTRUCTURACIO[0]) & (
        pl.col("import_pagat_usd") < FRANJA_ESTRUCTURACIO[1]
    )
    taula = taula.with_columns(
        (pl.col("import_pagat_usd") >= llindar["r1_import_usd_p995"]).alias("r1_import_alt"),
        franja.alias("r2_estructuracio"),
        (pl.col("n_sortints_24h") >= llindar["r3_n_sortints_24h_p995"]).alias(
            "r3_velocitat_sortida"
        ),
        (pl.col("n_entrants_24h") >= llindar["r4_n_entrants_24h_p995"]).alias(
            "r4_velocitat_entrada"
        ),
        pl.col("payment_format").is_in(llindar["r5_formats_risc"]).alias("r5_format_risc"),
    )
    taula = taula.with_columns(
        pl.sum_horizontal([pl.col(r).cast(pl.Int8) for r in REGLES]).alias("n_regles")
    )
    return taula.with_columns(
        (pl.col("n_regles") >= 1).alias("alguna_regla"),
        (pl.col("n_regles") >= 2).alias("dues_o_mes"),
    )


def avalua(transaccions: pl.DataFrame, particio: str) -> list[dict]:
    """Alertes per dia, precisió, recall i lift de cada regla, i AP del nombre de regles."""
    dies = max(
        (transaccions["timestamp"].max() - transaccions["timestamp"].min()).total_seconds() / 86400,
        1e-9,
    )
    positius = int(transaccions["is_laundering"].sum())
    prevalenca = float(transaccions["is_laundering"].mean())
    files = []
    for regla in REGLES + ["alguna_regla", "dues_o_mes"]:
        alertes = int(transaccions[regla].sum())
        encerts = transaccions.filter(pl.col(regla) & (pl.col("is_laundering") == 1)).height
        precisio = (encerts / alertes) if alertes else None
        files.append(
            {
                "particio": particio,
                "regla": regla,
                "alertes": alertes,
                "alertes_dia": alertes / dies,
                "precisio": precisio,
                "recall": encerts / positius,
                "lift": (precisio / prevalenca) if alertes else None,
                "ap": None,
            }
        )
    ap = float(
        average_precision_score(
            transaccions["is_laundering"].to_numpy(), transaccions["n_regles"].to_numpy()
        )
    )
    files.append(
        {
            "particio": particio,
            "regla": "AP(n_regles)",
            "alertes": None,
            "alertes_dia": None,
            "precisio": None,
            "recall": None,
            "lift": ap / prevalenca,
            "ap": ap,
        }
    )
    return files


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa els llindars i l'avaluació de C6."""
    taula = afegeix_velocitat(taula)
    comprova_finestres(taula)
    llindar = llindars(entrenament(taula))
    desa_json(llindar, SECCIO, "llindars.json")
    taula = aplica_regles(taula, llindar)
    files = []
    for particio in ["entrenament", "validacio"]:
        files += avalua(taula.filter(pl.col("particio") == particio), particio)
    resultat = pl.DataFrame(files)
    desa_csv(resultat, SECCIO, "linia_base_regles.csv")
    alguna = resultat.filter(
        (pl.col("particio") == "validacio") & (pl.col("regla") == "alguna_regla")
    ).row(0, named=True)
    informa(
        f"C6 regles (validació): alguna regla genera {alguna['alertes_dia']:.0f} alertes per dia, "
        f"precisió {alguna['precisio']:.4f}, recall {alguna['recall']:.4f}"
    )


def regles(arguments: list[str]) -> int:
    """Tasca «bloc2 regles»."""
    calcula(carrega_taula())
    return 0
