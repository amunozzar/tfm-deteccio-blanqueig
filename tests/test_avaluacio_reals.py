"""Comprovacions sobre les sortides reals del Bloc 3a (s'ometen si encara no s'han generat)."""

import json

import pytest

from tfm_aml.avaluacio.ablacio import ETIQUETES, RUTA_ABLACIO
from tfm_aml.avaluacio.protocol import carrega_protocol

pytestmark = pytest.mark.skipif(
    not (RUTA_ABLACIO / "sense_hora" / "resum.csv").exists(),
    reason="Executa primer «python -m tfm_aml bloc3 tot»",
)


def test_decisions_del_protocol():
    protocol = carrega_protocol()
    assert protocol["tram_final"]["tall"] == "2022-09-11 00:00"
    assert protocol["arrencada"]["hores"] == 24
    assert protocol["variables"]["excloses"] == ["dia_setmana"]


def test_hi_son_tots_els_esquemes_i_llavors():
    for etiqueta, config in ETIQUETES.items():
        fitxers = list((RUTA_ABLACIO / etiqueta).glob("S*_s*.json"))
        assert len(fitxers) == len(config["esquemes"]) * config["llavors"]


def test_particio_s1_coneguda():
    resultat = json.loads((RUTA_ABLACIO / "arrencada24" / "S1_s0.json").read_text(encoding="utf-8"))
    assert resultat["n_entrenament"] == 1931940 and resultat["positius_entrenament"] == 1975


@pytest.mark.skipif(not carrega_protocol().get("congelat"), reason="El protocol no està congelat")
def test_protocol_congelat_i_referencia_coneguda():
    from tfm_aml.avaluacio.protocol import verifica

    correcte, _ = verifica()
    assert correcte
    assert abs(carrega_protocol()["referencia"]["pi_ref"] - 0.0010920163347984445) < 1e-12


def test_referencies_del_protocol_conegudes():
    import polars as pl

    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    fitxer = RUTA_INFORMES_PROTOCOL / ETIQUETA / "resultats_llargs.csv"
    if not fitxer.exists():
        pytest.skip("Executa primer «python -m tfm_aml bloc3 referencies»")
    taula = pl.read_csv(fitxer).filter(
        (pl.col("plec") == "mitjana") & (pl.col("metrica") == "ap_std")
    )
    valors = dict(zip(taula["model"], taula["punt"], strict=True))
    assert abs(valors["ach:0"] - 0.006568565140460864) < 1e-12
    assert abs(valors["random:0"] - 0.0010940018441087838) < 1e-12
