"""Comprovacions sobre les sortides reals del Bloc 2 (s'ometen si encara no s'han generat)."""

import json

import pytest

from tfm_aml.eda.comu import RUTA_EDA
from tfm_aml.eda.paritat import COMPARACIONS, SORTIDES_NOVES
from tfm_aml.memoria.estil import RUTA_FIGURES

pytestmark = pytest.mark.skipif(
    not (RUTA_EDA / "seguiment" / "resum.json").exists(),
    reason="Executa primer «python -m tfm_aml bloc2 tot»",
)
FIGURES = [
    "prevalenca_per_format",
    "tipologies_per_dia",
    "volum_diari",
    "tram_final_per_hora",
    "perfil_horari",
    "graus_comptes",
]


def llegeix(nom: str) -> dict:
    return json.loads((RUTA_EDA / nom).read_text(encoding="utf-8"))


def test_hi_son_totes_les_sortides():
    fitxers = [nou for _, nou, _ in COMPARACIONS] + SORTIDES_NOVES
    falten = [f for f in fitxers if not (RUTA_EDA / f).is_file()]
    assert not falten


def test_hi_son_les_sis_figures_en_pdf_i_png():
    for nom in FIGURES:
        for extensio in ("pdf", "png"):
            assert (RUTA_FIGURES / "eda" / f"{nom}.{extensio}").is_file()


def test_xifres_conegudes_de_hi_small():
    etiquetes = llegeix("etiquetes/resum.json")
    assert etiquetes["n"] == 5078345 and etiquetes["n_positius"] == 5177
    temporal = llegeix("temporal/resum.json")
    assert temporal["tall_final"] == "2022-09-11 00:00:00"
    assert temporal["politica_recomanada"] == "C"


def test_cap_sortida_te_caracters_prohibits():
    prohibits = [chr(124), chr(8212), "=" * 4]
    for ruta in RUTA_EDA.rglob("*"):
        if ruta.suffix in (".csv", ".json"):
            text = ruta.read_text(encoding="utf-8")
            assert not any(p in text for p in prohibits), ruta
