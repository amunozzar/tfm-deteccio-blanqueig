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


def test_l_ordre_aleatori_de_d20():
    s = script()
    ids = np.arange(0, 200_000, dtype=np.int64)
    assert np.array_equal(s.barreja(ids, gfp.LLAVOR_ALEATORI), gfp.barreja(ids))
    assert len(np.unique(gfp.barreja(ids))) == len(ids)
    assert not np.array_equal(gfp.barreja(ids), gfp.barreja(ids, 7))
    a = pl.DataFrame(
        {
            "id_transaccio": list(range(1, 41)),
            "origen": [0] * 40,
            "desti": [1] * 40,
            "segons": [60] * 20 + [120] * 20,
            "import": [1.0] * 40,
        }
    )
    o = s.ordena(a, "aleatori", gfp.LLAVOR_ALEATORI)
    assert o["segons"].to_list() == a["segons"].to_list()
    assert sorted(o["id_transaccio"].to_list()[:20]) == list(range(1, 21))
    assert o["id_transaccio"].to_list()[:20] != list(range(1, 21))
    assert s.empremta_ordre(o["id_transaccio"].to_numpy()) == gfp.empremta_ordre_aleatori(a)
    assert gfp.noms_aleatori()[0].startswith("gfpa_") and len(gfp.noms_aleatori()) == 52


def test_la_variant_de_d20():
    from tfm_aml.models import gbdt, variants

    assert variants.columnes("e4", "gfp_alea") == gbdt.columnes("e4") + gfp.noms_aleatori()
    assert variants.nom_model("e4", "gfp_alea") == "e4_gfp_alea"
    d = variants.descripcio("e4", "gfp_alea")
    assert d["decisio"] == "D20" and d["scale_pos_weight"] == 1.0
    assert gbdt.signatura(variants.ESPECIFICACIO_D19).startswith("c6141a37b39c")


def test_les_regles_de_d20():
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
            "e4_gfp": [0.58, 0.585, 0.575],
            "e4_gfp_inv": [0.50, 0.51, 0.505],
            "e4_gfp_alea": [0.53, 0.535, 0.525],
        }
    )
    diagnostic = {
        "posicio": {"associada": False, "z": 1.0},
        "flux_intents": {"veredicte": "segueix el flux"},
    }
    r, linies = e4b.regles_d20(f, diagnostic)
    assert r["D20 regla E: l'ordre del fitxer aporta informació"] is True
    assert r["D20 sentit de la regla F"] == "millor"
    assert "ordre exacte d'arribada" in linies[-1]
    diagnostic["posicio"]["associada"] = True
    assert "artefacte" in e4b.lectura_d20(True, diagnostic)
    assert "equivalents" in e4b.lectura_d20(False, diagnostic)


def test_el_diagnostic_de_l_ordre():
    from datetime import datetime, timedelta

    from tfm_aml.variables import ordre_minut

    files = []
    for m in range(30):
        t = datetime(2022, 9, 1) + timedelta(minutes=m)
        # Les il·lícites són sempre les darreres del minut i la sortida va després de l'entrada.
        files += [(t, f"a{m}", f"b{m}", 0), (t, f"c{m}", f"d{m}", 0), (t, f"e{m}", f"f{m}", 0)]
        files += [(t, f"x{m}", f"y{m}", 1), (t, f"y{m}", f"z{m}", 1)]
    t = pl.DataFrame(
        files, schema=["timestamp", "compte_origen", "compte_desti", "is_laundering"], orient="row"
    ).with_row_index("id_transaccio")
    t = t.with_columns(
        pl.col("id_transaccio").alias("fila_fitxer"),
        pl.col("is_laundering").cast(pl.Int8),
        pl.when(pl.col("is_laundering") == 1)
        .then(pl.col("id_transaccio") // 5)
        .otherwise(None)
        .cast(pl.Int32)
        .alias("id_intent"),
    )
    d = ordre_minut.diagnostic_dades(t)
    assert d["ordre_global"]["files_enrere"] == 0
    assert d["posicio"]["associada"] and d["posicio"]["z"] > 3
    assert d["posicio"]["illicites_darreres"] == 0.5
    assert d["agrupament"]["illicites"]["agrupa"]
    assert d["flux_intents"]["parelles"] == 30
    assert d["flux_intents"]["veredicte"] == "segueix el flux"
    assert ordre_minut.wilson(0, 0)[0] != ordre_minut.wilson(0, 0)[0]
    assert len(ordre_minut.linies(d)) == 9
