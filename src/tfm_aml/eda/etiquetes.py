"""Bloc 2, C2: etiquetes, prevalença, tipologies, durada dels intents i positius sense tipologia."""

import polars as pl

from tfm_aml.eda.comu import (
    SENSE_TIPOLOGIA,
    carrega_taula,
    desa_csv,
    desa_json,
    informa,
    tall_final,
)

SECCIO = "etiquetes"
VARIABLES_PREVALENCA = [
    "particio",
    "tram_final",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "moneda_diferent",
    "mateix_banc",
    "autobucle",
    "dia_setmana",
]
VARIABLES_PERFIL = [
    "particio",
    "tram_final",
    "payment_format",
    "moneda_diferent",
    "autobucle",
    "mateix_banc",
]


def prevalenca_per(taula: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Prevalença de cada valor de la variable, el seu lift i la quota de positius."""
    global_ = taula["is_laundering"].mean()
    positius = int(taula["is_laundering"].sum())
    return (
        taula.group_by(variable)
        .agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("n_positius"))
        .with_columns((pl.col("n_positius") / pl.col("n")).alias("prevalenca"))
        .with_columns(
            (pl.col("prevalenca") / global_).alias("lift_global"),
            (pl.col("n_positius") / positius).alias("quota_positius"),
        )
        .sort(variable)
    )


def compta_per(positius: pl.DataFrame, columna: str) -> pl.DataFrame:
    """Positius de cada tipologia per a cada valor de la columna, en format ample."""
    return (
        positius.group_by("tipologia", columna)
        .len()
        .pivot(on=columna, index="tipologia", values="len")
        .fill_null(0)
    )


def tipologies(positius: pl.DataFrame) -> dict[str, pl.DataFrame]:
    resum = (
        positius.group_by("tipologia")
        .agg(pl.len().alias("n_positius"))
        .with_columns((pl.col("n_positius") / positius.height).alias("quota"))
        .sort("n_positius", "tipologia", descending=[True, False])
    )
    per_dia = compta_per(positius, "dia")
    dies = sorted(c for c in per_dia.columns if c != "tipologia")
    tram = (
        positius.filter(pl.col("tram_final"))
        .group_by("tipologia")
        .agg(pl.len().alias("n"))
        .sort("n", "tipologia", descending=[True, False])
    )
    return {
        "tipologies.csv": resum,
        "tipologies_per_particio.csv": compta_per(positius, "particio").sort("tipologia"),
        "tipologies_per_dia.csv": per_dia.select(["tipologia", *dies]).sort("tipologia"),
        "tipologies_tram_final.csv": tram,
    }


def durada_intents(taula: pl.DataFrame) -> pl.DataFrame:
    """Durada i mida dels intents per tipologia; justifica les finestres temporals."""
    tall, _ = tall_final(taula["timestamp"])
    intents = (
        taula.filter(pl.col("id_intent").is_not_null())
        .group_by("id_intent")
        .agg(
            pl.col("tipologia").first(),
            pl.len().alias("n_transaccions"),
            pl.col("timestamp").min().alias("primera"),
            pl.col("timestamp").max().alias("darrera"),
        )
        .with_columns(
            ((pl.col("darrera") - pl.col("primera")).dt.total_minutes() / 60).alias("durada_h"),
            ((pl.col("primera") < tall) & (pl.col("darrera") >= tall)).alias("creua_tall"),
        )
    )
    return (
        intents.group_by("tipologia")
        .agg(
            pl.len().alias("n_intents"),
            pl.col("n_transaccions").median().alias("n_transaccions_p50"),
            pl.col("durada_h").median().alias("durada_h_p50"),
            pl.col("durada_h").quantile(0.95).alias("durada_h_p95"),
            pl.col("durada_h").max().alias("durada_h_maxima"),
            pl.col("creua_tall").sum().alias("n_creuen_tall"),
        )
        .sort("tipologia")
    )


def perfil_sense_tipologia(positius: pl.DataFrame) -> pl.DataFrame:
    """Distribució de cada variable entre els positius amb tipologia i els que no en tenen."""
    amb = positius.with_columns((pl.col("tipologia") != SENSE_TIPOLOGIA).alias("amb_tipologia"))
    blocs = []
    for variable in VARIABLES_PERFIL:
        bloc = (
            amb.group_by("amb_tipologia", variable)
            .len()
            .with_columns(
                (pl.col("len") / pl.col("len").sum().over("amb_tipologia")).alias("quota")
            )
            .select(
                pl.lit(variable).alias("variable"),
                pl.col(variable).cast(pl.String).alias("valor"),
                "amb_tipologia",
                pl.col("len").alias("n"),
                "quota",
            )
            .sort("amb_tipologia", "valor")
        )
        blocs.append(bloc)
    return pl.concat(blocs)


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C2."""
    for variable in VARIABLES_PREVALENCA:
        desa_csv(prevalenca_per(taula, variable), SECCIO, f"prevalenca_per_{variable}.csv")
    positius = taula.filter(pl.col("is_laundering") == 1)
    for nom, resultat in tipologies(positius).items():
        desa_csv(resultat, SECCIO, nom)
    desa_csv(durada_intents(taula), SECCIO, "durada_intents.csv")
    perfil = perfil_sense_tipologia(positius)
    desa_csv(perfil, SECCIO, "perfil_sense_tipologia.csv")
    cobertura = float((positius["tipologia"] != SENSE_TIPOLOGIA).mean())
    resum = {
        "n": taula.height,
        "n_positius": int(taula["is_laundering"].sum()),
        "prevalenca": float(taula["is_laundering"].mean()),
        "cobertura": cobertura,
    }
    desa_json(resum, SECCIO, "resum.json")
    informa(
        f"C2 etiquetes: {resum['n_positius']} positius, prevalença {resum['prevalenca']:.6f}, "
        f"cobertura de tipologia {cobertura:.4f}"
    )


def etiquetes(arguments: list[str]) -> int:
    """Tasca «bloc2 etiquetes»."""
    calcula(carrega_taula())
    return 0
