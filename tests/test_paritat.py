"""Proves de les comparacions de paritat (regla R1 de l'entrada D0)."""

import polars as pl

from tfm_aml import paritat


def taula(**columnes):
    return pl.DataFrame(columnes)


def test_taules_iguals_amb_noms_antics_diferents():
    nova = taula(id_transaccio=[0, 1], amount_paid=[1.5, 2.5])
    antiga = taula(tx_id=[0, 1], amt_paid=[1.5, 2.5])
    correcte, detall = paritat.compara_taules(
        nova, antiga, {"tx_id": "id_transaccio", "amt_paid": "amount_paid"}
    )
    assert correcte, detall


def test_una_diferencia_real_per_sobre_de_la_tolerancia_es_detecta():
    correcte, detall = paritat.compara_taules(
        taula(x=[1.0, 2.0]), taula(x=[1.0, 2.0 * (1 + 1e-7)]), {}
    )
    assert not correcte and "diferència relativa" in detall


def test_una_diferencia_dins_de_la_tolerancia_s_accepta():
    correcte, _ = paritat.compara_taules(taula(x=[1e6]), taula(x=[1e6 * (1 + 1e-12)]), {})
    assert correcte


def test_els_enters_i_el_text_han_de_ser_identics():
    correcte, detall = paritat.compara_taules(
        taula(a=[1, 2], b=["x", "y"]), taula(a=[1, 3], b=["x", "z"]), {}
    )
    assert not correcte
    assert "a: 1 valors diferents" in detall and "b: 1 valors diferents" in detall


def test_tipus_columnes_i_files_diferents():
    assert not paritat.compara_taules(taula(a=[1]), taula(a=[1.0]), {})[0]
    assert not paritat.compara_taules(taula(a=[1]), taula(b=[1]), {})[0]
    assert not paritat.compara_taules(taula(a=[1]), taula(a=[1, 2]), {})[0]


def test_els_nuls_han_de_coincidir():
    assert paritat.compara_taules(taula(a=[1, None]), taula(a=[1, None]), {})[0]
    assert not paritat.compara_taules(taula(a=[1, None]), taula(a=[None, 1]), {})[0]


def test_diccionaris_amb_claus_niades_reanomenades():
    nou = {"files": 3, "nuls": {"timestamp": 0}, "prevalenca": 0.1}
    antic = {"n_rows": 3, "nulls": {"ts": 0}, "prevalence": 0.1 + 1e-12}
    correspondencia = {
        "n_rows": "files",
        "nulls": "nuls",
        "ts": "timestamp",
        "prevalence": "prevalenca",
    }
    assert paritat.compara_diccionaris(nou, antic, correspondencia)[0]
    assert not paritat.compara_diccionaris({**nou, "files": 4}, antic, correspondencia)[0]
