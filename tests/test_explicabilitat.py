"""Proves de l'explicabilitat i de les figures de l'escala del Bloc 5e (sense dades reals)."""

import numpy as np
import polars as pl

from tfm_aml.memoria import figures_escala
from tfm_aml.models import explicabilitat as ex
from tfm_aml.models import gbdt


def test_les_cinc_families_parteixen_les_50_variables_de_l_e4():
    noms = gbdt.columnes("e4")
    families = ex.families(noms)
    assert len(noms) == 50 and set(families.values()) == set(ex.FAMILIES)
    recompte = {f: sum(v == f for v in families.values()) for f in ex.FAMILIES}
    assert recompte["G1 transacció"] == 10
    assert recompte["G2 historial"] == 8 and recompte["G3 parell"] == 4
    assert recompte["G2 finestres"] + recompte["G3 estructura"] == 28


def test_els_subconjunts_son_reproduibles_i_correctes():
    rng = np.random.default_rng(0)
    s = rng.random(50_000)
    y = (rng.random(50_000) < 0.01).astype(np.int8)
    a = ex.subconjunts(s, y, 0.99)
    b = ex.subconjunts(s, y, 0.99)
    assert np.array_equal(a["mostra"], b["mostra"]) and len(a["mostra"]) == ex.MOSTRA
    assert np.array_equal(a["positius"], np.flatnonzero(y == 1))
    assert np.array_equal(a["alertes"], np.flatnonzero(s >= 0.99))


def test_els_exemples_salten_les_transaccions_sense_tipologia():
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1, 0.05])
    y = np.array([1, 1, 1, 0, 1, 1, 1])
    tipologia = np.array([2, 0, 0, -1, 1, 0, 1])
    noms = ["FAN-IN", "FAN-OUT", "sense_tipologia"]
    exemples = ex.tria_exemples(s, y, tipologia, noms, np.arange(5))
    assert [e[0] for e in exemples] == [
        "encert FAN-IN",
        "encert FAN-OUT",
        "falsa alarma",
        "positiu no alertat",
    ]
    assert exemples[0][1] == 1 and exemples[2][1] == 3


def test_l_estabilitat_no_depen_de_l_ordre_dels_noms_amb_empats():
    def files(noms, valors, plec):
        return [
            {"model": "m", "plec": plec, "subconjunt": "mostra", "variable": n, "mitjana_abs": v}
            for n, v in zip(noms, valors, strict=True)
        ]

    a = files(["a", "b", "c", "d"], [0.0, 0.0, 1.0, 2.0], "F1") + files(
        ["a", "b", "c", "d"], [0.0, 0.0, 2.0, 1.0], "F2"
    )
    b = files(["z", "y", "c", "d"], [0.0, 0.0, 1.0, 2.0], "F1") + files(
        ["z", "y", "c", "d"], [0.0, 0.0, 2.0, 1.0], "F2"
    )
    assert ex.estabilitat(a, ["m"], ["F1", "F2"]) == ex.estabilitat(b, ["m"], ["F1", "F2"])


def test_els_resultats_del_primer_informe_manen(tmp_path):
    for nom, punt in (("resultats_llargs.csv", 0.1), ("resultats_llargs_5d.csv", 0.9)):
        pl.DataFrame(
            {
                "model": ["e4:0"],
                "plec": ["mitjana"],
                "metrica": ["ap_std"],
                "punt": [punt],
                "inferior": [0.0],
                "superior": [1.0],
            }
        ).write_csv(tmp_path / nom)
    res = figures_escala.carrega_resultats(tmp_path)
    assert res[("e4:0", "mitjana", "ap_std")][0] == 0.1
    assert figures_escala.familia(res, "e4")["n"] == 1


def test_la_corba_pr_exacta_amb_empats():
    s = np.array([0.9, 0.9, 0.5, 0.1])
    y = np.array([1, 0, 1, 0])
    recall, precisio = figures_escala.punts_pr(s, y)
    assert np.allclose(recall, [0.5, 1.0, 1.0]) and np.allclose(precisio, [0.5, 2 / 3, 0.5])
