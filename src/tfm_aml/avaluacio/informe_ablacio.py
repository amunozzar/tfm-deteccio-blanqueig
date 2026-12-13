"""Bloc 3a: informe de l'ablació de particions (taula, bootstrap per clústers i figura).

Per a cada esquema es compara l'estimació interna (la seva pròpia validació) amb l'honesta (el
nucli de la prova cronològica). El biaix d'optimisme és la diferència entre totes dues, i el
biaix excedent és el que queda per sobre del de S1. La diferència honesta respecte de S1 es
contrasta amb un bootstrap per clústers aparellat (300 rèpliques, llavor 2024).
"""

import argparse

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.ablacio import ETIQUETES, RUTA_ABLACIO, RUTA_PUNTUACIONS, llegeix_resultats
from tfm_aml.avaluacio.context import construeix_context
from tfm_aml.avaluacio.esquemes import ESQUEMES
from tfm_aml.avaluacio.ordenacio import Ordenacio, clusters, comptes_clusters
from tfm_aml.memoria.estil import (
    PALETA,
    TEXT_SECUNDARI,
    aplica_estil,
    desa_figura,
    llegenda_dreta,
    plt,
)

registre = missatges.obte(__name__)

TITOLS = {
    "arrencada24": "24 h d'arrencada",
    "arrencada0": "sense arrencada",
    "arrencada48": "48 h d'arrencada",
    "sense_dreceres": "sense format ni moneda",
    "sense_hora": "sense l'hora del dia",
}
REPLIQUES = 300
LLAVOR_BOOTSTRAP = 2024
METRIQUES = [
    "interna_ap_std",
    "interna_lift",
    "interna_ap_std_ach",
    "prova_nucli_ap_std",
    "prova_nucli_ap",
    "prova_nucli_lift",
    "prova_nucli_ap_std_ach",
    "prova_nucli_recall_normalitzat240",
    "prova_nucli_precisio240",
    "prova_nucli_recall_normalitzat1000",
    "prova_nucli_recall240_amb_intent",
    "prova_nucli_recall240_sense_intent",
    "prova_completa_ap",
    "prova_completa_lift",
]


def resum_esquemes(resultats: pl.DataFrame) -> pl.DataFrame:
    """Mitjana i desviació entre llavors de cada mètrica, per esquema, i biaix d'optimisme."""
    ordre = {nom: i for i, nom in enumerate(ESQUEMES)}
    resum = (
        resultats.group_by("esquema")
        .agg(
            pl.len().alias("n_llavors"),
            *[pl.col(m).mean().alias(f"{m}_mitjana") for m in METRIQUES],
            *[pl.col(m).std().alias(f"{m}_desviacio") for m in METRIQUES],
            pl.col("prevalenca_entrenament").mean().alias("prevalenca_entrenament_mitjana"),
            pl.col("positius_entrenament").mean().alias("positius_entrenament_mitjana"),
            pl.col("positius_validacio").mean().alias("positius_validacio_mitjana"),
        )
        .sort(pl.col("esquema").replace_strict(ordre, default=99, return_dtype=pl.Int64))
    )
    interna, honesta = pl.col("interna_ap_std_mitjana"), pl.col("prova_nucli_ap_std_mitjana")
    resum = resum.with_columns(
        (interna - honesta).alias("biaix_ap_std"),
        ((interna - honesta) / honesta).alias("biaix_relatiu"),
        (pl.col("interna_ap_std_ach_mitjana") - pl.col("prova_nucli_ap_std_ach_mitjana")).alias(
            "biaix_ap_std_ach"
        ),
    )
    if "S1" not in resum["esquema"].to_list():
        raise SystemExit("Falta S1: el biaix excedent i el bootstrap es calculen respecte de S1.")
    biaix_s1 = float(resum.filter(pl.col("esquema") == "S1")["biaix_ap_std"][0])
    return resum.with_columns((pl.col("biaix_ap_std") - biaix_s1).alias("biaix_excedent"))


def bootstrap_respecte_s1(etiqueta: str, esquemes: list[str], arrencada: int) -> pl.DataFrame:
    """AP mitjana entre llavors de cada esquema en cada rèplica, aparellada entre esquemes."""
    ctx = construeix_context(arrencada, amb_variables=False)
    nucli = np.flatnonzero(ctx.univers & ctx.es_prova & ctx.nucli)
    y = ctx.y[nucli]
    pi = float(y.mean())
    cl, es_positiu = clusters(nucli, ctx)
    carpeta = RUTA_PUNTUACIONS / etiqueta
    ordenacions = {
        e: [Ordenacio(np.load(f), y, cl) for f in sorted(carpeta.glob(f"prova_nucli_{e}_s*.npy"))]
        for e in esquemes
    }
    rng = np.random.default_rng(LLAVOR_BOOTSTRAP)
    crua = {e: np.empty(REPLIQUES) for e in esquemes}
    estandard = {e: np.empty(REPLIQUES) for e in esquemes}
    for b in range(REPLIQUES):
        comptes = comptes_clusters(rng, es_positiu)
        for e, llista in ordenacions.items():
            valors = [o.ap_parella(comptes, pi) for o in llista]
            crua[e][b] = np.mean([a for a, _ in valors])
            estandard[e][b] = np.mean([a for _, a in valors])
    files = []
    for e in esquemes:
        d = crua[e] - crua["S1"]
        files.append(
            {
                "esquema": e,
                "prova_nucli_ap_error_bootstrap": float(crua[e].std(ddof=1)),
                "prova_nucli_ap_std_error": float(estandard[e].std(ddof=1)),
                "diferencia_ap_s1": float(d.mean()),
                "diferencia_inferior": float(np.percentile(d, 2.5)),
                "diferencia_superior": float(np.percentile(d, 97.5)),
                "probabilitat_diferencia_positiva": float((d > 0).mean()),
            }
        )
    return pl.DataFrame(files)


def figura(resum: pl.DataFrame, etiqueta: str, pi: float) -> None:
    aplica_estil()
    esquemes = resum["esquema"].to_list()
    x = np.arange(len(esquemes))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.errorbar(
        x - 0.1,
        resum["interna_ap_std_mitjana"].to_list(),
        yerr=resum["interna_ap_std_desviacio"].fill_null(0).to_list(),
        fmt="o",
        color=PALETA[6],
        capsize=3,
        label="Estimació interna (validació pròpia)",
    )
    ax.errorbar(
        x + 0.1,
        resum["prova_nucli_ap_std_mitjana"].to_list(),
        yerr=resum["prova_nucli_ap_std_error"].to_list(),
        fmt="s",
        color=PALETA[0],
        capsize=3,
        label="Prova cronològica (estimació honesta)",
    )
    ax.axhline(pi, color=TEXT_SECUNDARI, ls=":", lw=1.0, label="Ordenació aleatòria")
    ax.set_xticks(x, esquemes)
    ax.set_xlabel("Esquema de partició")
    ax.set_ylabel("AP estandarditzada")
    ax.set_title(f"Ablació de particions: {TITOLS[etiqueta]}")
    llegenda_dreta(ax)
    desa_figura(fig, f"ablacio_{etiqueta}", "ablacio")


def informe_etiqueta(etiqueta: str) -> pl.DataFrame:
    resultats = llegeix_resultats(etiqueta)
    if resultats.is_empty():
        raise SystemExit(f"No hi ha resultats de l'etiqueta {etiqueta}: executa «bloc3 ablacio».")
    resum = resum_esquemes(resultats)
    arrencada = int(resultats["arrencada"][0])
    boot = bootstrap_respecte_s1(etiqueta, resum["esquema"].to_list(), arrencada)
    error_llavors = (
        pl.col("interna_ap_std_desviacio").fill_null(0.0)
        / pl.col("n_llavors").cast(pl.Float64).sqrt()
    )
    resum = resum.join(boot, on="esquema", how="left").with_columns(
        (error_llavors.pow(2) + pl.col("prova_nucli_ap_std_error").pow(2))
        .sqrt()
        .alias("error_biaix")
    )
    resum.write_csv(RUTA_ABLACIO / etiqueta / "resum.csv")
    pi = float(resultats["prova_nucli_prevalenca"][0])
    figura(resum, etiqueta, pi)
    for fila in resum.iter_rows(named=True):
        registre.info(
            f"  {etiqueta} {fila['esquema']}: AP std interna {fila['interna_ap_std_mitjana']:.4f}, "
            f"honesta {fila['prova_nucli_ap_std_mitjana']:.4f}, biaix {fila['biaix_ap_std']:+.4f}, "
            f"diferència honesta amb S1 {fila['diferencia_ap_s1']:+.4f} "
            f"[{fila['diferencia_inferior']:+.4f}, {fila['diferencia_superior']:+.4f}]"
        )
    return resum


def informe_ablacio(arguments: list[str]) -> int:
    """Tasca «bloc3 informe-ablacio»: resum, bootstrap i figura de cada etiqueta."""
    lector = argparse.ArgumentParser(prog="bloc3 informe-ablacio")
    lector.add_argument("--etiqueta", choices=list(ETIQUETES), action="append")
    opcions = lector.parse_args(arguments)
    for etiqueta in opcions.etiqueta or list(ETIQUETES):
        informe_etiqueta(etiqueta)
    registre.info("Resums a reports/ablacio i figures a reports/figures/ablacio")
    return 0
