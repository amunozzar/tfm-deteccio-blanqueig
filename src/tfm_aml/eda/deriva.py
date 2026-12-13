"""Bloc 2, C3b: deriva entre particions amb l'estadístic de Kolmogorov-Smirnov i el PSI.

Es calcula dues vegades: amb totes les hores i descartant-ne les primeres 24, que en el
protocol només alimenten l'historial de les variables (arrencada en fred).
"""

from datetime import timedelta

import polars as pl
from scipy.stats import ks_2samp

from tfm_aml.eda.comu import (
    carrega_taula,
    desa_csv,
    informa,
    psi_categorica,
    psi_numerica,
    recomptes,
)

SECCIO = "deriva"
HORES_ARRENCADA = [0, 24]
PARELLES = [("entrenament", "validacio"), ("entrenament", "prova"), ("entrenament", "prova_nucli")]
NUMERIQUES = ["log_import"]
CATEGORIQUES = [
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "hora",
    "dia_setmana",
    "moneda_diferent",
    "mateix_banc",
    "autobucle",
    "is_laundering",
]


def vistes(taula: pl.DataFrame) -> dict[str, pl.DataFrame]:
    prova = taula.filter(pl.col("particio") == "prova")
    return {
        "entrenament": taula.filter(pl.col("particio") == "entrenament"),
        "validacio": taula.filter(pl.col("particio") == "validacio"),
        "prova": prova,
        "prova_nucli": prova.filter(~pl.col("tram_final")),
    }


def files_parella(a: pl.DataFrame, b: pl.DataFrame, poblacio: str, parella: str) -> list[tuple]:
    files = []
    for columna in NUMERIQUES:
        x, z = a[columna].to_numpy(), b[columna].to_numpy()
        files.append((poblacio, parella, columna, "ks", float(ks_2samp(x, z).statistic)))
        files.append((poblacio, parella, columna, "psi", psi_numerica(x, z)))
    for columna in CATEGORIQUES:
        if poblacio == "licites" and columna == "is_laundering":
            continue
        valor = psi_categorica(recomptes(a[columna]), recomptes(b[columna]))
        files.append((poblacio, parella, columna, "psi", valor))
    return files


def deriva(taula: pl.DataFrame, hores_arrencada: int) -> pl.DataFrame:
    """Taula llarga de deriva: població, parella, variable, mètrica i valor."""
    if hores_arrencada > 0:
        inici = taula["timestamp"].min() + timedelta(hours=hores_arrencada)
        taula = taula.filter(pl.col("timestamp") >= inici)
    base = vistes(taula)
    files = []
    for poblacio in ["totes", "licites"]:
        grups = {
            nom: (v if poblacio == "totes" else v.filter(pl.col("is_laundering") == 0))
            for nom, v in base.items()
        }
        for a, b in PARELLES:
            files += files_parella(grups[a], grups[b], poblacio, f"{a}->{b}")
    return pl.DataFrame(
        files, schema=["poblacio", "parella", "variable", "metrica", "valor"], orient="row"
    )


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa la deriva sense arrencada i amb 24 hores d'arrencada."""
    for hores in HORES_ARRENCADA:
        sufix = f"_arrencada{hores}h"
        llarga = deriva(taula, hores)
        desa_csv(llarga, SECCIO, f"deriva_llarga{sufix}.csv")
        ampla = llarga.pivot(
            on="parella", index=["poblacio", "variable", "metrica"], values="valor"
        ).sort(["poblacio", "metrica", "variable"])
        desa_csv(ampla, SECCIO, f"deriva{sufix}.csv")
        dia = llarga.filter(
            (pl.col("variable") == "dia_setmana")
            & (pl.col("poblacio") == "totes")
            & (pl.col("parella") == "entrenament->validacio")
        )["valor"][0]
        informa(f"C3b deriva (arrencada {hores} h): PSI del dia de la setmana {dia:.2f}")


def deriva_tasca(arguments: list[str]) -> int:
    """Tasca «bloc2 deriva»."""
    calcula(carrega_taula())
    return 0
