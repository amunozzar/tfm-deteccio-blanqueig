"""Bloc 2, C3: resolució temporal, empats, tram final i sostre de recall per pressupost.

El tram final són les hores posteriors a l'última hora amb volum de nucli. Té molt poques
transaccions i una prevalença molt alta, i per això es comparen tres polítiques: mantenir-lo
(A), retallar-lo (B) o mantenir-lo i informar també d'una vista neta de la prova (C).
"""

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from tfm_aml.avaluacio.particio import talls_cronologics
from tfm_aml.eda.comu import carrega_taula, desa_csv, desa_json, informa, tall_final

SECCIO = "temporal"
PRESSUPOSTOS = [240, 500, 1000, 2000]
REGLA_POLITICA = (
    "A si el tram final té menys de l'1 % dels positius de prova; si no, C (A i vista neta)"
)


def sostre(transaccions: pl.DataFrame, alertes_dia: int) -> float:
    """Recall màxim d'un classificador perfecte que només pot emetre k alertes cada dia."""
    per_dia = transaccions.group_by("dia").agg(pl.col("is_laundering").sum().alias("p"))
    total = per_dia["p"].sum()
    if total == 0:
        return float("nan")
    limitat = per_dia.select(pl.min_horizontal("p", pl.lit(alertes_dia)).alias("c"))["c"].sum()
    return float(limitat / total)


def resum_particio(transaccions: pl.DataFrame, vista: str) -> pl.DataFrame:
    return (
        transaccions.group_by("particio")
        .agg(
            pl.len().alias("n"),
            pl.col("is_laundering").sum().alias("n_positius"),
            pl.col("is_laundering").mean().alias("prevalenca"),
            pl.col("timestamp").min().alias("marca_minima"),
            pl.col("timestamp").max().alias("marca_maxima"),
        )
        .with_columns(pl.lit(vista).alias("vista"))
        .sort("marca_minima")
    )


def per_dia(taula: pl.DataFrame) -> pl.DataFrame:
    return (
        taula.group_by("dia")
        .agg(
            pl.len().alias("n_transaccions"),
            pl.col("is_laundering").sum().alias("n_positius"),
            pl.col("is_laundering").mean().alias("prevalenca"),
            pl.col("dia_setmana").first(),
            pl.col("tram_final").first(),
            pl.col("particio").first().alias("particio_inici"),
            pl.col("particio").last().alias("particio_final"),
        )
        .sort("dia")
    )


def nucli_i_tram_final(taula: pl.DataFrame) -> pl.DataFrame:
    return (
        taula.group_by("particio", "tram_final")
        .agg(
            pl.len().alias("n"),
            pl.col("is_laundering").sum().alias("n_positius"),
            pl.col("is_laundering").mean().alias("prevalenca"),
            pl.col("timestamp").min().alias("marca_minima"),
            pl.col("timestamp").max().alias("marca_maxima"),
        )
        .sort("particio", "tram_final")
    )


def perfil_horari(transaccions: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """Quota de transaccions lícites i il·lícites per hora del dia i distància de Jensen-Shannon."""
    perfil = (
        transaccions.group_by("hora")
        .agg(
            (pl.col("is_laundering") == 0).sum().alias("n_licites"),
            (pl.col("is_laundering") == 1).sum().alias("n_illicites"),
        )
        .sort("hora")
        .with_columns(
            (pl.col("n_licites") / pl.col("n_licites").sum()).alias("quota_licites"),
            (pl.col("n_illicites") / pl.col("n_illicites").sum()).alias("quota_illicites"),
        )
    )
    distancia = jensenshannon(
        perfil["quota_licites"].to_numpy(), perfil["quota_illicites"].to_numpy(), base=2
    )
    return perfil, float(distancia)


def empats(taula: pl.DataFrame) -> dict:
    """Quantes transaccions comparteixen minut: la resolució de la marca de temps és d'un minut."""
    per_minut = taula.group_by("timestamp").agg(pl.len().alias("n"))
    minuts = int((taula["timestamp"].max() - taula["timestamp"].min()).total_seconds() / 60) + 1
    return {
        "minuts_amb_transaccions": per_minut.height,
        "minuts_del_periode": minuts,
        "transaccions_minut_mitjana": float(per_minut["n"].mean()),
        "transaccions_minut_p50": float(per_minut["n"].median()),
        "transaccions_minut_p95": float(per_minut["n"].quantile(0.95)),
        "transaccions_minut_maxim": int(per_minut["n"].max()),
        "quota_minut_compartit": float(per_minut.filter(pl.col("n") > 1)["n"].sum() / taula.height),
    }


def politiques(taula: pl.DataFrame, nucli: pl.DataFrame) -> pl.DataFrame:
    """Particions amb cada política del tram final."""
    prova = taula.filter(pl.col("particio") == "prova")
    final_entrenament, final_validacio = talls_cronologics(nucli["timestamp"])
    retallat = nucli.with_columns(
        pl.when(pl.col("timestamp") < final_entrenament)
        .then(pl.lit("entrenament"))
        .when(pl.col("timestamp") < final_validacio)
        .then(pl.lit("validacio"))
        .otherwise(pl.lit("prova"))
        .alias("particio")
    )
    neta = prova.filter(~pl.col("tram_final")).with_columns(pl.lit("prova_nucli").alias("particio"))
    return pl.concat(
        [
            resum_particio(taula, "A_mantenir_tot"),
            resum_particio(neta, "C_vista_neta_de_prova"),
            resum_particio(retallat, "B_retallar"),
        ]
    )


def vistes(taula: pl.DataFrame, nucli: pl.DataFrame) -> dict[str, pl.DataFrame]:
    prova = taula.filter(pl.col("particio") == "prova")
    return {
        "entrenament": taula.filter(pl.col("particio") == "entrenament"),
        "validacio": taula.filter(pl.col("particio") == "validacio"),
        "prova": prova,
        "prova_nucli": prova.filter(~pl.col("tram_final")),
        "prova_tram_final": prova.filter(pl.col("tram_final")),
        "nucli": nucli,
    }


def sostres(vistes_: dict[str, pl.DataFrame]) -> pl.DataFrame:
    files = []
    for nom, transaccions in vistes_.items():
        dies = transaccions.group_by("dia").agg(
            pl.len().alias("n_transaccions"), pl.col("is_laundering").sum().alias("n_positius")
        )
        for k in PRESSUPOSTOS:
            files.append(
                {
                    "vista": nom,
                    "alertes_dia": k,
                    "sostre_recall": sostre(transaccions, k),
                    "positius_dia_mitjana": float(dies["n_positius"].mean()),
                    "n_dies": dies.height,
                    "dies_volum_inferior_k": int((dies["n_transaccions"] < k).sum()),
                }
            )
    return pl.DataFrame(files)


def per_hora(taula: pl.DataFrame) -> pl.DataFrame:
    """Transaccions i positius de cada hora, per a la figura del tram final."""
    return (
        taula.group_by(pl.col("timestamp").dt.truncate("1h").alias("inici_hora"))
        .agg(pl.len().alias("n"), pl.col("is_laundering").sum().alias("n_positius"))
        .sort("inici_hora")
    )


def resum(taula, tall, vistes_, dies, distancia, empats_) -> dict:
    positius_prova = int(vistes_["prova"]["is_laundering"].sum())
    tram = taula.filter(pl.col("tram_final"))
    tram_prova = vistes_["prova_tram_final"]
    quota_prova = float(tram_prova["is_laundering"].sum() / positius_prova)
    nucli_dies = dies.filter(~pl.col("tram_final"))
    rho, p = spearmanr(
        (nucli_dies["n_transaccions"] - nucli_dies["n_positius"]).to_numpy(),
        nucli_dies["n_positius"].to_numpy(),
    )
    return {
        "tall_final": str(tall),
        "files_tram_final": tram.height,
        "positius_tram_final": int(tram["is_laundering"].sum()),
        "quota_tram_positius_totals": float(
            tram["is_laundering"].sum() / taula["is_laundering"].sum()
        ),
        "quota_tram_positius_prova": quota_prova,
        "quota_tram_files_prova": float(tram_prova.height / vistes_["prova"].height),
        "prevalenca": {k: float(v["is_laundering"].mean()) for k, v in vistes_.items() if v.height},
        "spearman_dies_nucli": {"rho": float(rho), "p": float(p)},
        "jsd_hora_licites_illicites": distancia,
        "empats": empats_,
        "regla_decisio": REGLA_POLITICA,
        "politica_recomanada": "A" if quota_prova < 0.01 else "C",
    }


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C3."""
    tall, _ = tall_final(taula["timestamp"])
    nucli = taula.filter(~pl.col("tram_final"))
    dies = per_dia(taula)
    desa_csv(dies, SECCIO, "per_dia.csv")
    desa_csv(nucli_i_tram_final(taula), SECCIO, "nucli_i_tram_final.csv")
    perfil, distancia = perfil_horari(nucli)
    desa_csv(perfil, SECCIO, "perfil_horari.csv")
    desa_csv(per_hora(taula), SECCIO, "per_hora.csv")
    desa_csv(politiques(taula, nucli), SECCIO, "politiques_tram_final.csv")
    vistes_ = vistes(taula, nucli)
    desa_csv(sostres(vistes_), SECCIO, "sostre_pressupost.csv")
    dades = resum(taula, tall, vistes_, dies, distancia, empats(taula))
    desa_json(dades, SECCIO, "resum.json")
    informa(
        f"C3 temporal: tram final des de {dades['tall_final']}, {dades['files_tram_final']} files, "
        f"{dades['positius_tram_final']} positius ({dades['quota_tram_positius_prova']:.4f} dels "
        f"de prova); política recomanada {dades['politica_recomanada']}"
    )
    informa(f"C3 temporal: distància de Jensen-Shannon horària {np.round(distancia, 4)}")


def temporal(arguments: list[str]) -> int:
    """Tasca «bloc2 temporal»."""
    calcula(carrega_taula())
    return 0
