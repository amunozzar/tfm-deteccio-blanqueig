"""Bloc 1: tipus de canvi a dòlars estimats només amb la partició d'entrenament.

Per a cada parella de monedes (pagada i rebuda) es calcula la mediana de la raó entre l'import
rebut i el pagat. Els tipus a dòlars es propaguen des del dòlar: primer per les parelles que el
contenen i, dins de cada grup, per les parelles amb més transaccions.
"""

from datetime import datetime
from typing import Any, Optional

import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.particio import FORMAT_TALL, afegeix_particio, talls_cronologics
from tfm_aml.configuracio import RUTA_CONFIGS, carrega_yaml
from tfm_aml.dades.ingesta import RUTA_INFORMES_DADES, RUTA_TRANSACCIONS

registre = missatges.obte(__name__)

RUTA_TIPUS = RUTA_CONFIGS / "tipus_canvi.yaml"
MINIM_PARELLA_CONTROL = 100


def estima_parelles(transaccions: pl.DataFrame) -> pl.DataFrame:
    """Raó entre l'import rebut i el pagat per a cada parella de monedes diferents.

    Arguments:
        transaccions: Taula amb la columna «particio»; només s'usa l'entrenament.

    Retorna:
        Una fila per parella, ordenada per nombre de transaccions de més a menys.
    """
    entrenament = transaccions.filter(
        (pl.col("particio") == "entrenament")
        & (pl.col("payment_currency") != pl.col("receiving_currency"))
        & (pl.col("amount_paid") > 0)
    ).with_columns((pl.col("amount_received") / pl.col("amount_paid")).alias("rao"))
    return (
        entrenament.group_by(["payment_currency", "receiving_currency"])
        .agg(
            pl.len().alias("n"),
            pl.col("rao").median().alias("rao_mediana"),
            pl.col("rao").quantile(0.05).alias("rao_p05"),
            pl.col("rao").quantile(0.95).alias("rao_p95"),
        )
        .with_columns(
            ((pl.col("rao_p95") - pl.col("rao_p05")) / pl.col("rao_mediana")).alias(
                "dispersio_relativa"
            )
        )
        .sort(["n", "payment_currency", "receiving_currency"], descending=[True, False, False])
    )


def propaga_tipus(parelles: pl.DataFrame, base: str) -> tuple[dict[str, float], float]:
    """Dòlars per unitat de cada moneda i pitjor inconsistència entre parelles.

    Retorna:
        El diccionari de tipus i la diferència relativa màxima entre la raó directa d'una parella
        (amb almenys 100 transaccions) i la que implica el diccionari.
    """
    arestes = sorted(
        parelles.select("payment_currency", "receiving_currency", "rao_mediana", "n").iter_rows(),
        key=lambda aresta: (base not in (aresta[0], aresta[1]), -aresta[3]),
    )
    tipus = {base: 1.0}
    hi_ha_canvis = True
    while hi_ha_canvis:
        hi_ha_canvis = False
        for pagada, rebuda, rao, _ in arestes:  # una unitat de «pagada» són «rao» de «rebuda»
            if rebuda in tipus and pagada not in tipus:
                tipus[pagada] = rao * tipus[rebuda]
                hi_ha_canvis = True
            elif pagada in tipus and rebuda not in tipus:
                tipus[rebuda] = tipus[pagada] / rao
                hi_ha_canvis = True
    pitjor = 0.0
    for pagada, rebuda, rao, n in arestes:
        if n >= MINIM_PARELLA_CONTROL and pagada in tipus and rebuda in tipus:
            pitjor = max(pitjor, abs(tipus[pagada] / tipus[rebuda] / rao - 1.0))
    return tipus, pitjor


def carrega_tipus() -> dict[str, float]:
    """Dòlars per unitat de cada moneda, tal com els va desar la tasca «bloc1 tipus-canvi»."""
    with open(RUTA_TIPUS, encoding="utf-8") as fitxer:
        return yaml.safe_load(fitxer)["usd_per_unitat"]


def afegeix_imports_usd(
    transaccions: pl.DataFrame, tipus: Optional[dict[str, float]] = None
) -> pl.DataFrame:
    """Afegeix els imports pagat i rebut convertits a dòlars."""
    tipus = tipus or carrega_tipus()
    return transaccions.with_columns(
        (
            pl.col("amount_paid")
            * pl.col("payment_currency").replace_strict(tipus, return_dtype=pl.Float64)
        ).alias("import_pagat_usd"),
        (
            pl.col("amount_received")
            * pl.col("receiving_currency").replace_strict(tipus, return_dtype=pl.Float64)
        ).alias("import_rebut_usd"),
    )


def contingut_fitxer(
    base: str, talls: tuple[datetime, datetime], tipus: dict[str, float], pitjor: float
) -> dict[str, Any]:
    return {
        "moneda_base": base,
        "estimat_amb": "entrenament",
        "final_entrenament": talls[0].strftime(FORMAT_TALL),
        "final_validacio": talls[1].strftime(FORMAT_TALL),
        "usd_per_unitat": {moneda: float(valor) for moneda, valor in sorted(tipus.items())},
        "inconsistencia_relativa_maxima": float(pitjor),
    }


def tipus_canvi(arguments: list[str]) -> int:
    """Tasca «bloc1 tipus-canvi»: estima els tipus i els desa a configs/tipus_canvi.yaml."""
    columnes = ["timestamp", "payment_currency", "receiving_currency", "amount_paid"]
    transaccions = pl.read_parquet(RUTA_TRANSACCIONS, columns=columnes + ["amount_received"])
    talls = talls_cronologics(transaccions["timestamp"])
    transaccions = afegeix_particio(transaccions, *talls)
    base = carrega_yaml("dades.yaml")["moneda_base"]
    parelles = estima_parelles(transaccions)
    RUTA_INFORMES_DADES.mkdir(parents=True, exist_ok=True)
    parelles.write_csv(RUTA_INFORMES_DADES / "parelles_monedes.csv")
    tipus, pitjor = propaga_tipus(parelles, base)
    monedes = set(transaccions["payment_currency"].unique()).union(
        transaccions["receiving_currency"].unique()
    )
    sense_tipus = sorted(monedes - set(tipus))
    if sense_tipus:
        raise SystemExit(f"Monedes sense tipus de canvi: {', '.join(sense_tipus)}")
    contingut = contingut_fitxer(base, talls, tipus, pitjor)
    RUTA_TIPUS.write_text(
        yaml.safe_dump(contingut, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    registre.info(
        f"Talls: entrenament fins a {contingut['final_entrenament']}, "
        f"validació fins a {contingut['final_validacio']}"
    )
    registre.info(f"Parelles de monedes: {parelles.height}, monedes: {len(tipus)}")
    registre.info(f"Pitjor inconsistència relativa (parelles amb n >= 100): {pitjor:.6f}")
    registre.info(f"Escrit: {RUTA_TIPUS}")
    return 0
