"""Bloc 2, C5a: artefactes del simulador, només amb l'entrenament.

Busca senyals que un model podria aprendre però que són propis del generador sintètic: el
nombre de decimals, els imports rodons, la llei de Benford (Nigrini, 2012) i la regularitat dels
intervals i dels imports de cada compte.
"""

import numpy as np
import polars as pl

from tfm_aml.eda.comu import (
    carrega_taula,
    desa_csv,
    desa_json,
    entrenament,
    fila_efecte,
    informa,
    n_decimals,
    taula_comptes,
)

SECCIO = "artefactes"
LLAVOR = 42
MOSTRES_NUL_BENFORD = 200
MINIM_SORTINTS_REGULARITAT = 4


def decimals_i_rodons(transaccions: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Decimals i imports rodons en la moneda original, sense bitcoins."""
    sense_bitcoin = transaccions.filter(pl.col("payment_currency") != "Bitcoin")
    decimals = n_decimals(sense_bitcoin["amount_paid"].to_numpy())
    sense_bitcoin = sense_bitcoin.with_columns(pl.Series("n_decimals", decimals).cast(pl.Int8))
    enter = pl.col("n_decimals") == 0
    sense_bitcoin = sense_bitcoin.with_columns(
        enter.alias("enter"),
        (enter & (pl.col("amount_paid") % 100 == 0)).alias("multiple_100"),
        (enter & (pl.col("amount_paid") % 1000 == 0)).alias("multiple_1000"),
    )
    per_decimals = (
        sense_bitcoin.group_by("is_laundering", "n_decimals")
        .agg(pl.len().alias("n"))
        .with_columns((pl.col("n") / pl.col("n").sum().over("is_laundering")).alias("quota"))
        .sort("is_laundering", "n_decimals")
    )
    rodons = (
        sense_bitcoin.group_by("is_laundering")
        .agg(
            pl.len().alias("n"),
            pl.col("enter").mean().alias("quota_enters"),
            pl.col("multiple_100").mean().alias("quota_multiples_100"),
            pl.col("multiple_1000").mean().alias("quota_multiples_1000"),
        )
        .sort("is_laundering")
    )
    return per_decimals, rodons


def mad_benford(digits: np.ndarray) -> tuple[float, np.ndarray]:
    """Desviació absoluta mitjana respecte de Benford i quota observada de cada primer dígit."""
    esperada = np.log10(1 + 1 / np.arange(1, 10))
    observada = np.bincount(digits, minlength=10)[1:10] / len(digits)
    return float(np.mean(np.abs(observada - esperada))), observada


def benford(transaccions: pl.DataFrame, generador: np.random.Generator) -> dict:
    """MAD de les il·lícites comparada amb la de mostres lícites de la mateixa mida."""
    positius = transaccions.filter(pl.col("import_pagat_usd") > 0)
    imports = positius["import_pagat_usd"].to_numpy()
    etiquetes = positius["is_laundering"].to_numpy()
    digits = np.clip(np.floor(imports / 10 ** np.floor(np.log10(imports))).astype(int), 1, 9)
    licits, illicits = digits[etiquetes == 0], digits[etiquetes == 1]
    mad_licites, quota_licites = mad_benford(licits)
    mad_illicites, quota_illicites = mad_benford(illicits)
    nul = np.array(
        [
            mad_benford(generador.choice(licits, len(illicits), replace=False))[0]
            for _ in range(MOSTRES_NUL_BENFORD)
        ]
    )
    return {
        "mad_licites": mad_licites,
        "mad_illicites": mad_illicites,
        "n_illicites": int(len(illicits)),
        "nul_mad_p05": float(np.quantile(nul, 0.05)),
        "nul_mad_p50": float(np.quantile(nul, 0.5)),
        "nul_mad_p95": float(np.quantile(nul, 0.95)),
        "percentil_illicites_nul": float((nul < mad_illicites).mean()),
        "quota_digits_licites": quota_licites.round(4).tolist(),
        "quota_digits_illicites": quota_illicites.round(4).tolist(),
    }


def amb_intervals(transaccions: pl.DataFrame) -> pl.DataFrame:
    """Minuts des de la transacció anterior del mateix compte d'origen i si repeteix l'import."""
    return transaccions.sort("compte_origen", "id_transaccio").with_columns(
        pl.col("timestamp").diff().over("compte_origen").dt.total_minutes().alias("interval_min"),
        (
            pl.col("import_pagat_usd") == pl.col("import_pagat_usd").shift(1).over("compte_origen")
        ).alias("mateix_import_anterior"),
    )


def intervals_per_classe(ordenades: pl.DataFrame) -> pl.DataFrame:
    interval = pl.col("interval_min")
    return (
        ordenades.filter(interval.is_not_null())
        .group_by("is_laundering")
        .agg(
            pl.len().alias("n"),
            (interval == 0).mean().alias("quota_interval_zero"),
            interval.quantile(0.10).alias("p10"),
            interval.median().alias("p50"),
            interval.quantile(0.90).alias("p90"),
            pl.col("mateix_import_anterior").mean().alias("quota_mateix_import_anterior"),
        )
        .sort("is_laundering")
    )


def regularitat_comptes(transaccions: pl.DataFrame, ordenades: pl.DataFrame) -> pl.DataFrame:
    """Regularitat dels comptes amb almenys quatre sortides: implicats contra normals."""
    implicats = taula_comptes(transaccions).select(
        pl.col("compte").alias("compte_origen"), "implicat"
    )
    per_compte = (
        ordenades.group_by("compte_origen")
        .agg(
            pl.len().alias("n"),
            pl.col("interval_min").mean().alias("interval_mitjana"),
            pl.col("interval_min").std().alias("interval_desviacio"),
            pl.col("import_pagat_usd").mean().alias("import_mitjana"),
            pl.col("import_pagat_usd").std().alias("import_desviacio"),
            pl.col("mateix_import_anterior").mean().alias("quota_mateix_import"),
        )
        .filter(pl.col("n") >= MINIM_SORTINTS_REGULARITAT)
        .with_columns(
            (pl.col("interval_desviacio") / pl.col("interval_mitjana")).alias("cv_interval"),
            (pl.col("import_desviacio") / pl.col("import_mitjana")).alias("cv_import"),
        )
        .join(implicats, on="compte_origen", how="left")
    )
    implicat = per_compte["implicat"].cast(pl.Int8).to_numpy()
    files = [
        fila_efecte(v, per_compte[v].cast(pl.Float64).to_numpy(), implicat)
        for v in ["n", "cv_interval", "cv_import", "quota_mateix_import"]
    ]
    return pl.DataFrame([f for f in files if f is not None])


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C5a."""
    transaccions = entrenament(taula)
    generador = np.random.default_rng(LLAVOR)
    per_decimals, rodons = decimals_i_rodons(transaccions)
    desa_csv(per_decimals, SECCIO, "decimals.csv")
    desa_csv(rodons, SECCIO, "imports_rodons.csv")
    resultat_benford = benford(transaccions, generador)
    desa_json(resultat_benford, SECCIO, "benford.json")
    ordenades = amb_intervals(transaccions)
    desa_csv(intervals_per_classe(ordenades), SECCIO, "intervals_per_classe.csv")
    desa_csv(regularitat_comptes(transaccions, ordenades), SECCIO, "regularitat_comptes.csv")
    informa(
        f"C5a artefactes: MAD de Benford il·lícites {resultat_benford['mad_illicites']:.4f}, "
        f"percentil {resultat_benford['percentil_illicites_nul']:.3f} de la distribució nul·la"
    )


def artefactes(arguments: list[str]) -> int:
    """Tasca «bloc2 artefactes»."""
    calcula(carrega_taula())
    return 0
