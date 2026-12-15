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


def test_les_variants_de_d19():
    from tfm_aml.models import gbdt, variants

    e4 = gbdt.columnes("e4")
    assert variants.columnes("e4", "gfp") == e4 + gfp.noms_directe()
    assert variants.columnes("e4", "gfp_inv") == e4 + gfp.noms_invers()
    sense = variants.columnes("e4", "gfp_sp")
    assert len(sense) == 98 and not set(variants.HISTORIAL_PARELLA) & set(sense)
    assert variants.nom_model("e4", "gfp") == "e4_gfp"
    d = variants.descripcio("e4", "gfp")
    assert d["decisio"] == "D19" and d["scale_pos_weight"] == 1.0 and d["mode"] == "ajust"
    assert variants.columnes("e4", "s6") == e4


def test_les_regles_de_d19():
    from tfm_aml.models import e4b

    class Fals:
        def __init__(self, valors):
            self.valors = valors

        def familia(self, model):
            punts = self.valors[model]
            return {
                "mitjana": sum(punts) / len(punts),
                "soroll": max(punts) - min(punts),
                "punts": punts,
            }

    f = Fals(
        {
            "e4_s6": [0.48, 0.49, 0.47],
            "e4_gfp": [0.53, 0.54, 0.52],
            "e4_gfp_sp": [0.40, 0.41, 0.39],
            "e4_gfp_inv": [0.53, 0.535, 0.525],
        }
    )
    r, _ = e4b.regles_d19(f)
    assert r["D19 regla A: l'E4b canvia el nivell d'e4_s6"] is True
    assert r["D19 regla B: els patrons substitueixen la parella"] is False
    assert r["D19 regla C: l'ordre dins del minut influeix"] is False
