"""Proves de les comprovacions de l'entorn (Bloc 0)."""

import shutil

import pytest

from tfm_aml import entorn
from tfm_aml.configuracio import ARREL, carrega_yaml


def test_els_requisits_fixen_una_versio_per_biblioteca():
    requisits = entorn.llegeix_requisits(ARREL / "requirements.txt")
    assert requisits["xgboost"] == "3.4.1"
    assert requisits["polars"] == "2.1.0"
    assert "mlflow" not in requisits


def test_la_lectura_de_requisits_ignora_comentaris_i_linies_sense_versio(tmp_path):
    ruta = tmp_path / "requisits.txt"
    ruta.write_text("# comentari\nNumPy==2.5.5  # fixada\nsense-versio\n", encoding="utf-8")
    assert entorn.llegeix_requisits(ruta) == {"numpy": "2.5.5"}


def test_la_configuracio_de_l_entorn_te_els_camps_necessaris():
    configuracio = carrega_yaml("entorn.yaml")
    for camp in ("python", "ruta_antic", "fitxers_dades", "espai_minim_gb"):
        assert camp in configuracio


def test_les_dades_sintetiques_son_reproduibles_i_desequilibrades():
    x1, y1 = entorn.dades_sintetiques(5000)
    x2, y2 = entorn.dades_sintetiques(5000)
    assert (x1 == x2).all() and (y1 == y2).all()
    assert 0 < y1.mean() < 0.2


def test_bloqueja_versions_escriu_un_fitxer_ordenat(tmp_path, monkeypatch):
    monkeypatch.setattr(entorn, "ARREL", tmp_path)
    assert entorn.bloqueja_versions([]) == 0
    linies = (tmp_path / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
    assert linies == sorted(linies, key=str.lower)
    assert all("==" in linia for linia in linies)


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="aquest ordinador no té GPU NVIDIA")
def test_xgboost_entrena_a_la_gpu():
    assert entorn.dispositiu_xgboost().startswith("cuda")
