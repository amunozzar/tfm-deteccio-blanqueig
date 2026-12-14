"""Bloc 3: context compartit pels experiments d'avaluació.

El context reuneix, en vectors alineats per id_transaccio, tot el que necessiten les particions,
els models i les mètriques: l'etiqueta, l'intent i la tipologia (només per avaluar), les hores
des de l'inici de les dades, les marques de partició i, si cal, la matriu de variables.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import polars as pl

from tfm_aml.avaluacio.protocol import carrega_protocol, hora
from tfm_aml.variables.minimes import RUTA_VARIABLES_MINIMES, VARIABLES

ALERTES_DIA = 240
# Arrencada de referència per fixar el pressupost per fila, igual per a totes les etiquetes de
# l'ablació (així el pressupost no depèn de les hores d'arrencada que s'avaluen).
ARRENCADA_REFERENCIA = 24.0


@dataclass
class Context:
    arrencada: int
    variables: list[str]
    x: Optional[np.ndarray]
    y: np.ndarray
    intent: np.ndarray
    amb_intent: np.ndarray
    darrera_hora_intent: np.ndarray
    hores: np.ndarray
    ach: np.ndarray
    univers: np.ndarray
    es_entrenament: np.ndarray
    es_validacio: np.ndarray
    es_prova: np.ndarray
    nucli: np.ndarray
    hora_final_entrenament: float
    hora_final_validacio: float
    hora_tall: float
    alertes_per_fila: float
    tipologia: np.ndarray
    noms_tipologies: list[str]
    inici: Optional[datetime] = None


def taula_base(amb_variables: bool, variables: list[str]) -> pl.DataFrame:
    from tfm_aml.eda.comu import carrega_taula

    columnes = ["id_transaccio", "timestamp", "is_laundering", "payment_format"]
    taula = carrega_taula().select(*columnes, "id_intent", "tipologia")
    if amb_variables:
        matriu = pl.read_parquet(RUTA_VARIABLES_MINIMES, columns=["id_transaccio", *variables])
        taula = taula.join(matriu, on="id_transaccio", how="left")
    return taula.sort("id_transaccio")


def codis_tipologia(taula: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Codi de tipologia de cada fila (-1 a les lícites) i noms ordenats dels positius."""
    noms = sorted(taula.filter(pl.col("is_laundering") == 1)["tipologia"].unique().to_list())
    codis = taula.select(
        pl.col("tipologia").replace_strict(
            noms, list(range(len(noms))), default=-1, return_dtype=pl.Int16
        )
    )
    return codis.to_series().to_numpy(), noms


def hores_des_de(taula: pl.DataFrame, inici) -> tuple[np.ndarray, np.ndarray]:
    """Hores de cada fila i hora de l'última transacció del seu intent (NaN si no en té)."""

    def hores(expressio: pl.Expr) -> pl.Expr:
        return (expressio - pl.lit(inici)).dt.total_seconds() / 3600.0

    darrera = (
        pl.when(pl.col("id_intent").is_not_null())
        .then(pl.col("timestamp").max().over("id_intent"))
        .otherwise(None)
    )
    auxiliar = taula.select(hores(pl.col("timestamp")).alias("h"), hores(darrera).alias("darrera"))
    return auxiliar["h"].to_numpy(), auxiliar["darrera"].fill_null(float("nan")).to_numpy()


def construeix_context(
    hores_arrencada: Optional[int] = None,
    excloses: Sequence[str] = (),
    amb_variables: bool = True,
) -> Context:
    """Construeix el context a partir de la taula d'anàlisi, el protocol i les variables mínimes."""
    protocol = carrega_protocol()
    arrencada = int(protocol["arrencada"]["hores"] if hores_arrencada is None else hores_arrencada)
    variables = [v for v in VARIABLES if v not in set(excloses)]
    taula = taula_base(amb_variables, variables)
    inici = taula["timestamp"].min()
    hores, darrera = hores_des_de(taula, inici)

    def h(text: str) -> float:
        return (hora(text) - inici).total_seconds() / 3600.0

    particio = protocol["particio_cronologica"]
    h_entrenament, h_validacio = h(particio["final_entrenament"]), h(particio["final_validacio"])
    h_tall = h(protocol["tram_final"]["tall"])
    intent = taula["id_intent"].fill_null(-1).to_numpy().astype(np.int64)
    tipologia, noms = codis_tipologia(taula)
    nucli = hores < h_tall
    files_referencia = int(((hores >= ARRENCADA_REFERENCIA) & nucli).sum())
    dies_referencia = (h_tall - ARRENCADA_REFERENCIA) / 24.0
    x = taula.select(variables).to_numpy().astype(np.float32) if amb_variables else None
    return Context(
        arrencada=arrencada,
        variables=variables,
        x=x,
        y=taula["is_laundering"].to_numpy().astype(np.int8),
        intent=intent,
        amb_intent=intent >= 0,
        darrera_hora_intent=darrera,
        hores=hores,
        ach=(taula["payment_format"] == "ACH").to_numpy(),
        univers=hores >= arrencada,
        es_entrenament=hores < h_entrenament,
        es_validacio=(hores >= h_entrenament) & (hores < h_validacio),
        es_prova=hores >= h_validacio,
        nucli=nucli,
        hora_final_entrenament=h_entrenament,
        hora_final_validacio=h_validacio,
        hora_tall=h_tall,
        alertes_per_fila=float(ALERTES_DIA / (files_referencia / dies_referencia)),
        tipologia=tipologia,
        noms_tipologies=noms,
        inici=inici,
    )
