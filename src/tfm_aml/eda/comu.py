"""Bloc 2: càrrega de la taula d'anàlisi i utilitats comunes de l'exploració.

Regla de domini, heretada del projecte antic: la qualitat, les etiquetes, el temps i la deriva
descriuen tot el conjunt, perquè informen decisions sobre les dades; els comptes, la xarxa, els
artefactes, el camuflatge i les regles fan servir només l'entrenament, perquè informen decisions
sobre variables i llindars (Kaufman et al., 2012).
"""

import json
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import polars as pl
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.metrics import roc_auc_score

from tfm_aml import missatges
from tfm_aml.avaluacio.particio import afegeix_particio, talls_cronologics
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.dades.ingesta import RUTA_TRANSACCIONS
from tfm_aml.dades.tipologies import RUTA_TIPOLOGIES
from tfm_aml.dades.tipus_canvi import afegeix_imports_usd

registre = missatges.obte(__name__)

RUTA_EDA = RUTA_INFORMES / "eda"
SENSE_TIPOLOGIA = "sense_tipologia"
LICITA = "licita"
# Una hora forma part del nucli si té almenys aquestes transaccions; el tram final comença
# l'hora següent a l'última hora de nucli.
MINIM_TRANSACCIONS_HORA_NUCLI = 200

COLUMNES_BASE = [
    "id_transaccio",
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "compte_origen",
    "compte_desti",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]


# Tram final


def transaccions_per_hora(marques: pl.Series) -> pl.DataFrame:
    """Nombre de transaccions de cada hora que en té alguna, ordenat per hora."""
    return (
        marques.to_frame("timestamp")
        .group_by(pl.col("timestamp").dt.truncate("1h").alias("inici_hora"))
        .agg(pl.len().alias("n"))
        .sort("inici_hora")
    )


def tall_final(
    marques: pl.Series, minim: int = MINIM_TRANSACCIONS_HORA_NUCLI
) -> tuple[datetime, pl.DataFrame]:
    """Inici del tram final: l'hora següent a l'última hora amb volum de nucli.

    Retorna:
        La marca de temps del tall i el recompte de transaccions per hora.
    """
    per_hora = transaccions_per_hora(marques)
    ultima_hora_nucli = per_hora.filter(pl.col("n") >= minim)["inici_hora"].max()
    return ultima_hora_nucli + timedelta(hours=1), per_hora


# Càrrega


def carrega_taula() -> pl.DataFrame:
    """Taula d'anàlisi: transaccions amb partició, imports en dòlars, tipologia i derivades.

    La tipologia només serveix per descriure les dades; cap model no la fa servir.
    """
    transaccions = pl.read_parquet(RUTA_TRANSACCIONS, columns=COLUMNES_BASE)
    talls = talls_cronologics(transaccions["timestamp"])
    transaccions = afegeix_imports_usd(afegeix_particio(transaccions, *talls))
    tipologies = pl.read_parquet(RUTA_TIPOLOGIES).select("id_transaccio", "id_intent", "tipologia")
    taula = transaccions.join(tipologies, on="id_transaccio", how="left").sort("id_transaccio")
    tall, _ = tall_final(taula["timestamp"])
    return taula.with_columns(
        pl.col("timestamp").dt.date().alias("dia"),
        pl.col("timestamp").dt.hour().alias("hora"),
        pl.col("timestamp").dt.weekday().alias("dia_setmana"),
        (pl.col("from_bank") == pl.col("to_bank")).alias("mateix_banc"),
        (pl.col("payment_currency") != pl.col("receiving_currency")).alias("moneda_diferent"),
        (pl.col("compte_origen") == pl.col("compte_desti")).alias("autobucle"),
        pl.col("import_pagat_usd").clip(lower_bound=1e-9).log10().alias("log_import"),
        (pl.col("timestamp") >= tall).alias("tram_final"),
        pl.when(pl.col("is_laundering") == 0)
        .then(pl.lit(LICITA))
        .when(pl.col("tipologia").is_null())
        .then(pl.lit(SENSE_TIPOLOGIA))
        .otherwise(pl.col("tipologia"))
        .alias("tipologia"),
    )


def entrenament(taula: pl.DataFrame) -> pl.DataFrame:
    """Files de la partició d'entrenament."""
    return taula.filter(pl.col("particio") == "entrenament")


def taula_comptes(transaccions: pl.DataFrame) -> pl.DataFrame:
    """Una fila per compte amb l'activitat sortint i entrant de les transaccions donades."""
    sortides = (
        transaccions.group_by("compte_origen")
        .agg(
            pl.len().alias("n_sortints"),
            pl.col("compte_desti").n_unique().alias("n_contraparts_sortints"),
            pl.col("import_pagat_usd").sum().alias("suma_sortints"),
            pl.col("is_laundering").sum().alias("n_illicites_sortints"),
        )
        .rename({"compte_origen": "compte"})
    )
    entrades = (
        transaccions.group_by("compte_desti")
        .agg(
            pl.len().alias("n_entrants"),
            pl.col("compte_origen").n_unique().alias("n_contraparts_entrants"),
            pl.col("import_pagat_usd").sum().alias("suma_entrants"),
            pl.col("is_laundering").sum().alias("n_illicites_entrants"),
        )
        .rename({"compte_desti": "compte"})
    )
    comptes = sortides.join(entrades, on="compte", how="full", coalesce=True).fill_null(0)
    illicites = pl.col("n_illicites_sortints") + pl.col("n_illicites_entrants")
    return comptes.with_columns(
        (illicites > 0).alias("implicat"),
        (illicites / (pl.col("n_sortints") + pl.col("n_entrants"))).alias("fraccio_illicites"),
        ((pl.col("suma_entrants") + 1.0) / (pl.col("suma_sortints") + 1.0)).alias(
            "rao_entrada_sortida"
        ),
    )


# Estadística


def n_decimals(imports: np.ndarray, maxim: int = 8) -> np.ndarray:
    """Nombre mínim de decimals (de 0 a «maxim») que representa cada import."""
    decimals = np.full(imports.shape, maxim, dtype=np.int8)
    trobat = np.zeros(imports.shape, dtype=bool)
    for k in range(maxim + 1):
        escalat = imports * (10.0**k)
        encaixa = (~trobat) & (np.abs(escalat - np.rint(escalat)) < 1e-4)
        decimals[encaixa] = k
        trobat = np.logical_or(trobat, encaixa)
    return decimals


def psi_recomptes(esperats, observats, epsilon: float = 1e-6) -> float:
    """Índex d'estabilitat de la població (PSI) a partir de dos vectors de recomptes."""
    p = np.asarray(esperats, dtype=float)
    q = np.asarray(observats, dtype=float)
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    p = np.clip(p / p.sum(), epsilon, None)
    q = np.clip(q / q.sum(), epsilon, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_numerica(esperats: np.ndarray, observats: np.ndarray, intervals: int = 10) -> float:
    """PSI d'una variable numèrica amb intervals definits pels quantils dels esperats."""
    vores = np.unique(np.quantile(esperats, np.linspace(0, 1, intervals + 1)))
    if len(vores) < 3:
        return 0.0
    vores[0], vores[-1] = -np.inf, np.inf
    p, _ = np.histogram(esperats, bins=vores)
    q, _ = np.histogram(observats, bins=vores)
    return psi_recomptes(p, q)


def psi_categorica(esperats: dict, observats: dict) -> float:
    """PSI d'una variable categòrica a partir dels recomptes de cada categoria."""
    claus = sorted(set(esperats).union(observats), key=str)
    return psi_recomptes([esperats.get(k, 0) for k in claus], [observats.get(k, 0) for k in claus])


def recomptes(serie: pl.Series) -> dict:
    """Recompte de cada valor de la sèrie, amb els valors convertits a text."""
    taula = serie.cast(pl.String).value_counts()
    return dict(
        zip(taula[taula.columns[0]].to_list(), taula[taula.columns[1]].to_list(), strict=True)
    )


def fila_efecte(nom: str, valors, implicat) -> Optional[dict[str, Any]]:
    """Comptes implicats (1) contra normals (0): AUC, biserial de rangs, KS, medianes i p.

    L'AUC és l'estadístic A de Vargha i Delaney (2000). Retorna None si algun dels dos grups té
    menys de 10 comptes amb valor finit.
    """
    x = np.asarray(valors, dtype=float)
    y = np.asarray(implicat).astype(int)
    finit = np.isfinite(x)
    x, y = x[finit], y[finit]
    implicats, normals = x[y == 1], x[y == 0]
    if len(implicats) < 10 or len(normals) < 10:
        return None
    auc = roc_auc_score(y, x)
    prova = mannwhitneyu(implicats, normals, alternative="two-sided", method="asymptotic")
    return {
        "variable": nom,
        "n_implicats": len(implicats),
        "n_normals": len(normals),
        "mediana_implicats": float(np.median(implicats)),
        "mediana_normals": float(np.median(normals)),
        "auc": float(auc),
        "rank_biserial": float(2 * auc - 1),
        "ks_d": float(ks_2samp(implicats, normals).statistic),
        "p_mann_whitney": float(prova.pvalue),
    }


# Sortides


def ruta_seccio(seccio: str):
    ruta = RUTA_EDA / seccio
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def desa_csv(taula: pl.DataFrame, seccio: str, nom: str) -> None:
    """Desa una taula a reports/eda/<seccio>/<nom>."""
    taula.write_csv(ruta_seccio(seccio) / nom)


def desa_json(dades: dict[str, Any], seccio: str, nom: str) -> None:
    """Desa un diccionari a reports/eda/<seccio>/<nom>, en UTF-8 i amb sagnat."""
    text = json.dumps(dades, indent=2, ensure_ascii=False, default=str)
    (ruta_seccio(seccio) / nom).write_text(text + "\n", encoding="utf-8")


def informa(missatge: str) -> None:
    registre.info(missatge)
