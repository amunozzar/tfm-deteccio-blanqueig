"""Comprovacions sobre les sortides reals del Bloc 4b (s'ometen si encara no s'han generat)."""

import json

import pytest
import yaml

from tfm_aml.variables.flux import RUTA_MICROLOTS
from tfm_aml.variables.sensibilitat_delta import RUTA_CONFIG

pytestmark = pytest.mark.skipif(
    not (RUTA_MICROLOTS / "sensibilitat_delta.json").exists(),
    reason="Executa primer «python -m tfm_aml bloc4 flux» i «bloc4 delta»",
)


def test_paritat_del_flux_correcta():
    dades = json.loads((RUTA_MICROLOTS / "paritat_flux.json").read_text(encoding="utf-8"))
    assert all(r["correcta"] for r in dades["resultats"])
    assert {r["delta_s"] for r in dades["resultats"]} == {60, 300, 900, 3600}


def test_delta_d_operacio():
    configuracio = yaml.safe_load(RUTA_CONFIG.read_text(encoding="utf-8"))
    assert configuracio["delta_s"] == 900
    assert configuracio["decisio"] == "D9"
