"""Bloc 2, C1: qualitat de les dades.

Cada comprovació es documenta amb les files afectades de cada classe, perquè una decisió de
neteja que elimini sobretot positius canviaria el problema.
"""

import polars as pl

from tfm_aml.dades.tipus_canvi import carrega_tipus
from tfm_aml.eda.comu import carrega_taula, desa_csv, desa_json, informa

SECCIO = "qualitat"
# Separador de les llistes dins d'una cel·la (la guia d'estil no admet la barra vertical).
SEPARADOR_LLISTA = ";"
CLAU_DUPLICATS = [
    "timestamp",
    "compte_origen",
    "compte_desti",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
]


def fila_comprovacio(taula: pl.DataFrame, nom: str, condicio: pl.Expr) -> dict:
    grup = taula.filter(condicio)
    n = grup.height
    illicites = int((grup["is_laundering"] == 1).sum())
    return {
        "comprovacio": nom,
        "n": n,
        "percentatge_total": round(100 * n / taula.height, 4),
        "n_licites": n - illicites,
        "n_illicites": illicites,
        "prevalenca_grup": (illicites / n) if n else None,
    }


def comprovacions(taula: pl.DataFrame) -> pl.DataFrame:
    """Files afectades per cada comprovació de qualitat, separades per classe."""
    bitcoin = pl.any_horizontal(
        pl.col("payment_currency") == "Bitcoin", pl.col("receiving_currency") == "Bitcoin"
    )
    mateixa_moneda_imports_diferents = (~pl.col("moneda_diferent")) & (
        (pl.col("amount_paid") - pl.col("amount_received")).abs() > 0.005
    )
    files = [
        fila_comprovacio(taula, "autobucle (origen igual a destí)", pl.col("autobucle")),
        fila_comprovacio(taula, "import pagat <= 0", pl.col("amount_paid") <= 0),
        fila_comprovacio(taula, "import rebut <= 0", pl.col("amount_received") <= 0),
        fila_comprovacio(taula, "import pagat < 0.01", pl.col("amount_paid") < 0.01),
        fila_comprovacio(
            taula, "mateixa moneda i imports diferents", mateixa_moneda_imports_diferents
        ),
        fila_comprovacio(taula, "moneda diferent", pl.col("moneda_diferent")),
        fila_comprovacio(taula, "mateix banc", pl.col("mateix_banc")),
        fila_comprovacio(taula, "format Bitcoin", pl.col("payment_format") == "Bitcoin"),
        fila_comprovacio(taula, "moneda Bitcoin (pagada o rebuda)", bitcoin),
    ]
    return pl.DataFrame(files)


def duplicats(taula: pl.DataFrame) -> dict:
    """Duplicats exactes (mateixa clau completa) i grups amb etiquetes contradictòries."""
    grups = taula.group_by(CLAU_DUPLICATS).agg(
        pl.len().alias("n"),
        pl.col("is_laundering").sum().alias("n_positius"),
        pl.col("is_laundering").n_unique().alias("k_etiquetes"),
    )
    repetits = grups.filter(pl.col("n") > 1)
    return {
        "grups_duplicats": repetits.height,
        "files_sobrants": int((repetits["n"] - 1).sum()),
        "files_en_grups_duplicats": int(repetits["n"].sum()),
        "positius_en_grups_duplicats": int(repetits["n_positius"].sum()),
        "grups_amb_etiquetes_contradictories": int((repetits["k_etiquetes"] > 1).sum()),
    }


def imports_per_classe(taula: pl.DataFrame) -> pl.DataFrame:
    import_usd = pl.col("import_pagat_usd")
    return (
        taula.group_by("is_laundering")
        .agg(
            pl.len().alias("n"),
            import_usd.min().alias("minim"),
            import_usd.quantile(0.01).alias("p01"),
            import_usd.quantile(0.50).alias("p50"),
            import_usd.quantile(0.99).alias("p99"),
            import_usd.quantile(0.999).alias("p999"),
            import_usd.max().alias("maxim"),
        )
        .sort("is_laundering")
    )


def format_per_moneda_diferent(taula: pl.DataFrame) -> pl.DataFrame:
    return (
        taula.group_by("payment_format", "moneda_diferent")
        .agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("n_positius"))
        .sort("payment_format", "moneda_diferent")
    )


def parelles_compte_banc(taula: pl.DataFrame) -> pl.DataFrame:
    """Parelles úniques (codi de compte, banc) d'origen i de destí."""
    return pl.concat(
        [
            taula.select(
                pl.col("from_account").alias("codi_compte"), pl.col("from_bank").alias("banc")
            ),
            taula.select(
                pl.col("to_account").alias("codi_compte"), pl.col("to_bank").alias("banc")
            ),
        ]
    ).unique()


def comptes_en_diversos_bancs(taula: pl.DataFrame) -> pl.DataFrame:
    """Codis de compte que apareixen en més d'un banc (per això el compte inclou el banc)."""
    return (
        parelles_compte_banc(taula)
        .group_by("codi_compte")
        .agg(pl.col("banc").sort().alias("bancs"), pl.len().alias("k"))
        .filter(pl.col("k") > 1)
        .with_columns(pl.col("bancs").list.join(SEPARADOR_LLISTA))
        .sort("k", descending=True)
    )


def col_lisions_bancs(taula: pl.DataFrame) -> pl.DataFrame:
    """Codis de banc diferents que serien el mateix si es llegissin com a enter («070» i «70»)."""
    bancs = pl.concat([taula["from_bank"], taula["to_bank"]]).unique()
    return (
        pl.DataFrame({"banc": bancs})
        .with_columns(pl.col("banc").cast(pl.Int64, strict=False).alias("com_a_enter"))
        .group_by("com_a_enter")
        .agg(pl.col("banc").sort().alias("variants"), pl.len().alias("k"))
        .filter(pl.col("k") > 1)
        .with_columns(pl.col("variants").list.join(SEPARADOR_LLISTA))
        .sort("k", descending=True)
    )


def preu_bitcoin(taula: pl.DataFrame) -> pl.DataFrame:
    """Preu implícit del bitcoin en dòlars segons la mida de l'import en bitcoins."""
    tipus = carrega_tipus()
    paga_bitcoin = pl.col("payment_currency") == "Bitcoin"
    rebuda_usd = pl.col("receiving_currency").replace_strict(tipus, return_dtype=pl.Float64)
    pagada_usd = pl.col("payment_currency").replace_strict(tipus, return_dtype=pl.Float64)
    bitcoin = taula.filter(
        pl.col("moneda_diferent")
        & pl.any_horizontal(paga_bitcoin, pl.col("receiving_currency") == "Bitcoin")
    ).with_columns(
        pl.when(paga_bitcoin)
        .then(pl.col("amount_paid"))
        .otherwise(pl.col("amount_received"))
        .alias("import_btc"),
        pl.when(paga_bitcoin)
        .then(pl.col("amount_received") * rebuda_usd / pl.col("amount_paid"))
        .otherwise(pl.col("amount_paid") * pagada_usd / pl.col("amount_received"))
        .alias("preu_implicit"),
    )
    tram = (
        pl.when(pl.col("import_btc") < 1e-3)
        .then(pl.lit("a_<0.001"))
        .when(pl.col("import_btc") < 1e-2)
        .then(pl.lit("b_0.001-0.01"))
        .when(pl.col("import_btc") < 1e-1)
        .then(pl.lit("c_0.01-0.1"))
        .otherwise(pl.lit("d_>=0.1"))
    )
    return (
        bitcoin.with_columns(tram.alias("tram"))
        .group_by("tram")
        .agg(
            pl.len().alias("n"),
            pl.col("preu_implicit").median().alias("mediana"),
            pl.col("preu_implicit").quantile(0.05).alias("p05"),
            pl.col("preu_implicit").quantile(0.95).alias("p95"),
        )
        .with_columns(
            ((pl.col("p95") - pl.col("p05")) / pl.col("mediana")).alias("dispersio_relativa")
        )
        .sort("tram")
    )


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C1."""
    taula_comprovacions = comprovacions(taula)
    desa_csv(taula_comprovacions, SECCIO, "comprovacions.csv")
    resum_duplicats = duplicats(taula)
    desa_json(resum_duplicats, SECCIO, "duplicats.json")
    desa_csv(imports_per_classe(taula), SECCIO, "imports_per_classe.csv")
    desa_csv(format_per_moneda_diferent(taula), SECCIO, "format_per_moneda_diferent.csv")
    diversos = comptes_en_diversos_bancs(taula)
    desa_csv(diversos, SECCIO, "comptes_en_diversos_bancs.csv")
    col_lisions = col_lisions_bancs(taula)
    desa_csv(col_lisions, SECCIO, "col_lisions_bancs.csv")
    desa_csv(preu_bitcoin(taula), SECCIO, "preu_bitcoin.csv")
    autobucles = taula_comprovacions.row(0, named=True)
    informa(
        f"C1 qualitat: {autobucles['n']} autobucles, "
        f"{resum_duplicats['grups_duplicats']} grups duplicats, "
        f"{diversos.height} codis de compte en diversos bancs, "
        f"{col_lisions.height} col·lisions de bancs si es llegeixen com a enter"
    )


def qualitat(arguments: list[str]) -> int:
    """Tasca «bloc2 qualitat»."""
    calcula(carrega_taula())
    return 0
