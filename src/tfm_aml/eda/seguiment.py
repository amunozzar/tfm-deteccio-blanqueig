"""Bloc 2, C7 i C7b: diagnòstics de seguiment de tot el conjunt, sense cap model.

Documenten l'arrencada del simulador (el format Reinvestment només existeix el primer dia), el
lot de mitjanit, la composició dels positius en riyals saudites, els intents que creuen
particions i la prevalença quan es descarten les primeres 24 hores. El projecte antic només
escrivia a la consola algunes d'aquestes taules; ara totes es desen.
"""

from datetime import timedelta

import polars as pl

from tfm_aml.eda.comu import carrega_taula, desa_csv, desa_json, informa
from tfm_aml.eda.temporal import perfil_horari

SECCIO = "seguiment"
MONEDES_SEGUIMENT = ["Saudi Riyal", "Euro", "US Dollar"]


def arrencada(taula: pl.DataFrame, primer_dia) -> dict[str, pl.DataFrame]:
    per_dia = (
        taula.group_by("dia", "payment_format")
        .len()
        .pivot(on="payment_format", index="dia", values="len")
        .fill_null(0)
        .sort("dia")
    )
    formats = sorted(c for c in per_dia.columns if c != "dia")
    primeres_hores = (
        taula.filter(pl.col("dia") == primer_dia)
        .group_by(pl.col("timestamp").dt.truncate("1h").alias("inici_hora"), "payment_format")
        .len()
        .pivot(on="payment_format", index="inici_hora", values="len")
        .fill_null(0)
        .sort("inici_hora")
        .head(4)
    )
    minuts = (
        taula.group_by("timestamp")
        .agg(
            pl.len().alias("n"),
            (pl.col("payment_format") == "Reinvestment").sum().alias("n_reinvestment"),
            pl.col("autobucle").sum().alias("n_autobucles"),
        )
        .sort(["n", "timestamp"], descending=[True, False])
        .head(8)
    )
    return {
        "format_per_dia.csv": per_dia.select(["dia", *formats]),
        "primeres_hores_dia1.csv": primeres_hores,
        "minuts_mes_carregats.csv": minuts,
    }


def moneda_per_particio(taula: pl.DataFrame) -> pl.DataFrame:
    return (
        taula.filter(pl.col("payment_currency").is_in(MONEDES_SEGUIMENT))
        .group_by("payment_currency", "particio")
        .agg(
            pl.len().alias("n"),
            pl.col("is_laundering").sum().alias("n_positius"),
            pl.col("is_laundering").mean().alias("prevalenca"),
        )
        .sort("payment_currency", "particio")
    )


def intents_entre_particions(taula: pl.DataFrame) -> pl.DataFrame:
    intents = (
        taula.filter(pl.col("id_intent").is_not_null())
        .group_by("id_intent")
        .agg(pl.col("tipologia").first(), pl.col("particio").n_unique().alias("k"))
    )
    return (
        intents.group_by("tipologia")
        .agg(
            pl.len().alias("n_intents"),
            (pl.col("k") > 1).mean().alias("quota_diverses_particions"),
        )
        .sort("tipologia")
    )


def hora0_per_dia(taula: pl.DataFrame) -> pl.DataFrame:
    """Hora 0 contra hora 1 de cada dia (només lícites del nucli): hi ha un lot a mitjanit?"""
    return (
        taula.filter((pl.col("is_laundering") == 0) & ~pl.col("tram_final") & (pl.col("hora") <= 1))
        .group_by("dia", "hora")
        .len()
        .pivot(on="hora", index="dia", values="len")
        .sort("dia")
        .rename({"0": "h0", "1": "h1"})
        .with_columns((pl.col("h0") / pl.col("h1")).alias("rao_h0_h1"))
    )


def minut_mes_carregat_per_dia(taula: pl.DataFrame) -> pl.DataFrame:
    return (
        taula.group_by("timestamp")
        .agg(pl.len().alias("n"))
        .with_columns(pl.col("timestamp").dt.date().alias("dia"))
        .sort(["n", "timestamp"], descending=[True, False])
        .group_by("dia", maintain_order=True)
        .first()
        .sort("dia")
    )


def autobucles_per_format(taula: pl.DataFrame, primer_dia) -> pl.DataFrame:
    return (
        taula.filter(pl.col("autobucle"))
        .group_by("payment_format")
        .agg(pl.len().alias("n"), (pl.col("dia") == primer_dia).sum().alias("n_dia1"))
        .sort(["n", "payment_format"], descending=[True, False])
    )


def prevalenca_despres_arrencada(taula: pl.DataFrame) -> pl.DataFrame:
    inici = taula["timestamp"].min() + timedelta(hours=24)
    return (
        taula.filter(pl.col("timestamp") >= inici)
        .group_by("particio", "tram_final")
        .agg(
            pl.len().alias("n"),
            pl.col("is_laundering").sum().alias("n_positius"),
            pl.col("is_laundering").mean().alias("prevalenca"),
        )
        .sort("particio", "tram_final")
    )


def riyal(taula: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Positius pagats en riyals saudites per tipologia i intents que en contenen algun."""
    positius = taula.filter(
        (pl.col("is_laundering") == 1) & (pl.col("payment_currency") == "Saudi Riyal")
    )
    per_tipologia = (
        positius.group_by("tipologia")
        .agg(pl.len().alias("n"))
        .sort(["n", "tipologia"], descending=[True, False])
    )
    intents = taula.filter(pl.col("id_intent").is_not_null())["id_intent"].n_unique()
    amb_riyal = positius.filter(pl.col("id_intent").is_not_null())["id_intent"].n_unique()
    return per_tipologia, {"intents_amb_riyal": int(amb_riyal), "intents_totals": int(intents)}


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C7 i C7b."""
    primer_dia = taula["dia"].min()
    for nom, resultat in arrencada(taula, primer_dia).items():
        desa_csv(resultat, SECCIO, nom)
    desa_csv(moneda_per_particio(taula), SECCIO, "moneda_per_particio.csv")
    desa_csv(intents_entre_particions(taula), SECCIO, "intents_entre_particions.csv")
    sense_dia1 = taula.filter(~pl.col("tram_final") & (pl.col("dia") > primer_dia))
    perfil, distancia = perfil_horari(sense_dia1)
    desa_csv(perfil, SECCIO, "perfil_horari_sense_dia1.csv")
    desa_csv(hora0_per_dia(taula), SECCIO, "hora0_per_dia.csv")
    desa_csv(minut_mes_carregat_per_dia(taula), SECCIO, "minut_mes_carregat_per_dia.csv")
    desa_csv(autobucles_per_format(taula, primer_dia), SECCIO, "autobucles_per_format.csv")
    desa_csv(prevalenca_despres_arrencada(taula), SECCIO, "prevalenca_despres_arrencada.csv")
    per_tipologia, intents = riyal(taula)
    desa_csv(per_tipologia, SECCIO, "riyal_per_tipologia.csv")
    resum = {"jsd_hora_licites_illicites_sense_dia1": distancia, **intents}
    desa_json(resum, SECCIO, "resum.json")
    informa(
        f"C7 seguiment: distància de Jensen-Shannon horària sense el primer dia {distancia:.4f}; "
        f"intents amb riyals {intents['intents_amb_riyal']} de {intents['intents_totals']}"
    )


def seguiment(arguments: list[str]) -> int:
    """Tasca «bloc2 seguiment»."""
    calcula(carrega_taula())
    return 0
