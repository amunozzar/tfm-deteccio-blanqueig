"""Comprovacions sobre les sortides reals del Bloc 1 (s'ometen si encara no s'han generat)."""

import polars as pl
import pytest

from tfm_aml.dades.ingesta import RUTA_TRANSACCIONS
from tfm_aml.dades.tipologies import RUTA_TIPOLOGIES

pytestmark = pytest.mark.skipif(
    not RUTA_TRANSACCIONS.exists(), reason="Executa primer «python -m tfm_aml bloc1 tot»"
)


@pytest.fixture(scope="module")
def transaccions():
    return pl.read_parquet(RUTA_TRANSACCIONS)


def test_identificadors_contigus(transaccions):
    assert transaccions["id_transaccio"].min() == 0
    assert transaccions["id_transaccio"].max() == transaccions.height - 1
    assert transaccions["id_transaccio"].n_unique() == transaccions.height


def test_ordre_temporal_i_desempat_per_fila(transaccions):
    assert transaccions["timestamp"].is_sorted()
    desordenades = transaccions.select(
        (
            (pl.col("timestamp") == pl.col("timestamp").shift(1))
            & (pl.col("fila_fitxer") <= pl.col("fila_fitxer").shift(1))
        ).sum()
    ).item()
    assert desordenades == 0


def test_sense_nuls_i_etiqueta_binaria(transaccions):
    assert transaccions.null_count().sum_horizontal().item() == 0
    assert set(transaccions["is_laundering"].unique().to_list()) <= {0, 1}


@pytest.mark.skipif(not RUTA_TIPOLOGIES.exists(), reason="Executa primer «bloc1 tipologies»")
def test_les_tipologies_nomes_assignen_positius_un_sol_cop(transaccions):
    assignacio = pl.read_parquet(RUTA_TIPOLOGIES)
    assert assignacio["id_transaccio"].n_unique() == assignacio.height
    etiquetes = transaccions.join(assignacio.select("id_transaccio"), on="id_transaccio")
    assert (etiquetes["is_laundering"] == 1).all()
