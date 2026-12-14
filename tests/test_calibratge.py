"""Proves del calibratge isotònic de D14 (sense dades reals)."""

import numpy as np
import polars as pl
import pytest

from tfm_aml.models import calibratge


def dades(n=4000, llavor=0):
    rng = np.random.default_rng(llavor)
    s = rng.random(n)
    y = (rng.random(n) < 0.02 + 0.3 * s**4).astype(np.int8)
    return s, y


def test_el_calibrador_desat_dona_el_mateix_que_scikit_learn():
    from sklearn.isotonic import IsotonicRegression

    s, y = dades()
    calibrador = calibratge.ajusta_isotonica(s[:3000], y[:3000])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(s[:3000], y[:3000].astype(float))
    prova = np.concatenate([s[3000:], [-1.0, 2.0]])
    np.testing.assert_allclose(calibratge.aplica(calibrador, prova), iso.predict(prova), atol=1e-12)


def test_la_probabilitat_calibrada_es_monotona_i_dins_de_0_i_1():
    s, y = dades()
    p = calibratge.aplica(calibratge.ajusta_isotonica(s, y), np.sort(s))
    assert np.all(np.diff(p) >= 0)
    assert p.min() >= 0 and p.max() <= 1


def test_brier_i_ece_en_casos_coneguts():
    y = np.array([0, 0, 1, 1])
    assert calibratge.brier(y.astype(float), y) == 0.0
    assert calibratge.brier(np.full(4, 0.5), y) == pytest.approx(0.25)
    assert calibratge.ece(np.full(4, 0.5), y, grups=2) == pytest.approx(0.5)
    assert calibratge.resum(np.full(4, 0.5), y)["quocient"] == pytest.approx(1.0)


def test_sense_positius_no_es_pot_calibrar():
    with pytest.raises(ValueError):
        calibratge.ajusta_isotonica(np.arange(5.0), np.zeros(5))


def test_el_model_calibrat_retorna_dues_columnes_que_sumen_1():
    class Constant:
        def predict_proba(self, x):
            return np.column_stack([1 - x[:, 0], x[:, 0]])

    calibrador = {"x": [0.0, 1.0], "y": [0.1, 0.3]}
    q = calibratge.Calibrat(Constant(), calibrador).predict_proba(np.array([[0.0], [0.5], [1.0]]))
    np.testing.assert_allclose(q[:, 1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(q.sum(axis=1), 1.0)


def taula_regles(guanys_s6=15, desplacament_ap=0.0):
    files = []
    for model in calibratge.MODELS:
        for llavor in range(5):
            for i, plec in enumerate(("F1", "F2", "F3")):
                k = llavor * 3 + i
                crua = 0.01
                calibrada = 0.001 if (model == "e4" or k < guanys_s6) else 0.02
                ap = 0.4 + 0.001 * llavor + (desplacament_ap if model == "e4_s6" else 0.0)
                for classe, brier in (("crua", crua), ("calibrada", calibrada)):
                    files.append(
                        {
                            "model": model,
                            "llavor": llavor,
                            "plec": plec,
                            "classe": classe,
                            "brier": brier,
                            "ece": 0.0,
                            "quocient": 1.0,
                            "ap_std": ap,
                        }
                    )
    return pl.DataFrame(files)


def test_regla_a_demana_13_de_15():
    resultats, _ = calibratge.regles_d14(taula_regles(guanys_s6=13))
    assert resultats["D14 regla A: el calibratge és útil per a e4_s6"] is True
    resultats, _ = calibratge.regles_d14(taula_regles(guanys_s6=12))
    assert resultats["D14 regla A: el calibratge és útil per a e4_s6"] is False


def test_regla_b_compara_la_diferencia_amb_el_soroll_mes_gran():
    resultats, _ = calibratge.regles_d14(taula_regles(desplacament_ap=0.003))
    assert resultats["D14 regla B: e4_s6 canvia el nivell de l'E4"] is False
    resultats, _ = calibratge.regles_d14(taula_regles(desplacament_ap=0.05))
    assert resultats["D14 regla B: e4_s6 canvia el nivell de l'E4"] is True
