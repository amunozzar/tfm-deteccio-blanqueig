"""Proves de les variables del Graph Feature Preprocessor (Bloc 6) que no necessiten Snap ML."""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

from tfm_aml.variables import gfp

ARREL = Path(__file__).resolve().parents[1]


def script():
    especificacio = importlib.util.spec_from_file_location(
        "gfp_calcula", ARREL / "scripts" / "gfp_calcula.py"
    )
    modul = importlib.util.module_from_spec(especificacio)
    especificacio.loader.exec_module(modul)
    return modul


def test_els_noms_segueixen_l_ordre_del_preprocessador():
    noms = gfp.noms()
    assert len(noms) == 52 and len(set(noms)) == 52
    assert noms[:4] == [
        "ventall_entrada_2",
        "ventall_entrada_3a4",
        "ventall_entrada_5a9",
        "ventall_entrada_10mes",
    ]
    assert (
        noms[28] == "origen_sortides_contraparts" and noms[-1] == "desti_entrades_import_variancia"
    )
    assert all(n.startswith("gfp_") for n in gfp.noms_directe())
    assert all(n.startswith("gfpi_") for n in gfp.noms_invers())


def test_la_signatura_depen_de_la_configuracio():
    c = gfp.configuracio()
    assert gfp.signatura(c) == gfp.signatura()
    assert gfp.signatura({**c, "longitud_cicles_simples": 6}) != gfp.signatura(c)


def test_parametres_del_preprocessador():
    p = script().parametres(gfp.configuracio())
    assert p["time_window"] == 86400 and p["vertex_stats_cols"] == [4]
    for patro in ("fan", "degree", "scatter-gather", "temp-cycle", "lc-cycle"):
        assert (
            p[patro] is True and p[f"{patro}_tw"] == 86400 and p[f"{patro}_bins"] == [2, 3, 5, 10]
        )


def test_l_ordre_dins_del_minut_i_els_talls():
    s = script()
    a = pl.DataFrame(
        {
            "id_transaccio": [3, 1, 2, 4],
            "origen": [0, 0, 1, 1],
            "desti": [1, 2, 2, 0],
            "segons": [60, 0, 60, 120],
            "import": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert s.ordena(a, "directe")["id_transaccio"].to_list() == [1, 2, 3, 4]
    assert s.ordena(a, "invers")["id_transaccio"].to_list() == [1, 3, 2, 4]
    m = s.matriu_arestes(s.ordena(a, "directe"))
    assert m.shape == (4, 5) and m.dtype == np.float64
    segons = np.array([0, 60, 60, 60, 60, 120], dtype=float)
    assert s.talls(segons, [0.3]) == [3]


def test_l_exposicio_al_mateix_minut():
    a = pl.DataFrame(
        {
            "id_transaccio": [1, 2, 3, 4],
            "origen": [0, 0, 5, 6],
            "desti": [1, 2, 6, 7],
            "segons": [60, 60, 60, 120],
            "import": [1.0, 1.0, 1.0, 1.0],
        }
    )
    e = gfp.exposicio_mateix_minut(a)
    assert e["exposades"] == 1 and e["arestes"] == 4
