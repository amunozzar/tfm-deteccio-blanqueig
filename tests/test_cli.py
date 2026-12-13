"""Proves del punt d'entrada de les tasques."""

import importlib

from tfm_aml import cli


def test_sense_arguments_llista_les_tasques(capsys):
    assert cli.main([]) == 0
    sortida = capsys.readouterr().out
    assert "bloc0 entorn" in sortida
    assert "bloc0 registra" in sortida


def test_una_tasca_inexistent_retorna_2(capsys):
    assert cli.main(["bloc0", "no-existeix"]) == 2
    assert "No existeix la tasca" in capsys.readouterr().out


def test_totes_les_tasques_apunten_a_funcions_existents():
    for tasques in cli.TASQUES.values():
        for modul, funcio, descripcio in tasques.values():
            assert callable(getattr(importlib.import_module(modul), funcio))
            assert descripcio
