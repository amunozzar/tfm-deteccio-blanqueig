"""Proves de l'anàlisi d'errors i del cost de D24 (Bloc 8d)."""

import numpy as np
import pytest

from tfm_aml.avaluacio.metriques import Puntuacions
from tfm_aml.models import analisi_errors as ae
from tfm_aml.models import cost_models


def puntuacions_amb_empats(n=3000, llavor=0):
    generador = np.random.default_rng(llavor)
    y = (generador.random(n) < 0.05).astype(np.int8)
    s = np.round(generador.random(n) + 0.3 * y, 2)
    return s, y


def test_el_credit_reprodueix_el_recall_del_protocol_amb_empats():
    s, y = puntuacions_amb_empats()
    for dies in (0.5, 1.0, 1.7):
        esperat = Puntuacions(s, y).estadistics(dies=dies)
        for b in (240, 1000):
            credit = ae.credit_positius(s, y, dies, b)
            assert credit.shape == (int(y.sum()),)
            assert np.all((credit >= 0) & (credit <= 1))
            assert credit.mean() == pytest.approx(esperat[f"recall{b}"], abs=1e-12)


def test_el_credit_segueix_l_ordre_dels_positius():
    s = np.array([0.9, 0.1, 0.8, 0.2, 0.7])
    y = np.array([0, 1, 1, 0, 1], dtype=np.int8)
    credit = ae.credits_plec(s, y, 1 / 240 * 2, (240,))[0][240]
    assert credit.tolist() == [0.0, 1.0, 0.0]


def test_el_rang_mitja_es_l_auc():
    sklearn = pytest.importorskip("sklearn.metrics")
    s, y = puntuacions_amb_empats(llavor=1)
    assert ae.rang_positius(s, y).mean() == pytest.approx(sklearn.roc_auc_score(y, s), abs=1e-12)


def test_l_ap_d_un_subconjunt_treu_els_altres_positius():
    s, y = puntuacions_amb_empats(llavor=2)
    tots = np.ones(len(y), bool)
    complet = Puntuacions(s, y).estadistics(pi_ref=0.001)["ap_std"]
    assert ae.ap_subconjunt(s, y, tots, 0.001) == pytest.approx(complet)
    mascara = np.arange(len(y)) % 2 == 0
    files = np.logical_or(y == 0, mascara)
    esperat = Puntuacions(s[files], y[files]).estadistics(pi_ref=0.001)["ap_std"]
    assert ae.ap_subconjunt(s, y, mascara, 0.001) == pytest.approx(esperat)
    assert np.isnan(ae.ap_subconjunt(s, y, np.zeros(len(y), bool), 0.001))


def test_falsos_positius_compta_les_alertes_del_pressupost():
    s = np.array([0.9, 0.8, 0.7, 0.1])
    y = np.array([0, 1, 0, 1])
    ordre = np.argsort(-s, kind="stable")
    implicats = np.array([True, False, False, True])
    assert ae.falsos_positius(ordre, y, 3 / 240, implicats) == (3, 2, 1)


def graf_aleatori(n=4000, nodes=60, minuts=6000, llavor=3):
    generador = np.random.default_rng(llavor)
    minut = np.sort(generador.integers(0, minuts, n))
    return generador.integers(0, nodes, n), generador.integers(0, nodes, n), minut


def test_la_visibilitat_coincideix_amb_el_mostreig_de_les_gnn():
    torch = pytest.importorskip("torch")
    from tfm_aml.models.graf_temporal import construeix, veins_entrada, veins_sortida

    origen, desti, minut = graf_aleatori()
    g = construeix(origen, desti, minut)
    v = ae.Veinatge(origen, desti, minut)
    generador = np.random.default_rng(4)
    comprovades = 0
    for i in generador.choice(np.arange(2000, len(minut)), 150, replace=False):
        m = int(minut[i])
        for node in (int(origen[i]), int(desti[i])):
            t_node, t_tall = torch.tensor([node]), torch.tensor([m])
            entrada = set(veins_entrada(g, t_node, t_tall, ae.VEINS)[0][0].tolist()) - {-1}
            sortida = set(veins_sortida(g, t_node, t_tall, ae.VEINS)[0][0].tolist()) - {-1}
            finestra = np.logical_and(minut < m, minut >= m - ae.FINESTRA)
            toca = np.logical_or(origen == node, desti == node)
            for j in np.flatnonzero(np.logical_and(finestra, toca))[:30]:
                assert v.visible(int(j), (node,), m) == (int(j) in entrada or int(j) in sortida)
                comprovades += 1
    assert comprovades > 500


def test_categories_de_context_de_l_intent():
    # Comptes: 0 -> 1 (objectiu, minut 3000). Arestes de l'intent: 2 -> 0 al minut 2990 (finestra),
    # 1 -> 5 al minut 100 (anterior a 24 h), 0 -> 7 al minut 3000 (mateix minut), 8 -> 9 (no toca).
    origen = np.array([2, 1, 0, 8, 0])
    desti = np.array([0, 5, 7, 9, 1])
    minut = np.array([2990, 100, 3000, 2995, 3000])
    v = ae.Veinatge(origen, desti, minut)
    intent = np.arange(5)
    assert ae.context_positiu(v, 4, intent) == ("a la finestra", "visible")
    assert ae.context_positiu(v, 4, intent[[1, 2, 3, 4]]) == ("només abans de 24 h", "")
    assert ae.context_positiu(v, 4, intent[[2, 3, 4]]) == ("només al mateix minut", "")
    assert ae.context_positiu(v, 4, intent[[3, 4]]) == ("cap", "")


def test_el_context_es_truncat_si_hi_ha_deu_arestes_mes_recents():
    origen = np.r_[2, np.full(10, 3), 0]
    desti = np.r_[0, np.zeros(10, int), 1]
    minut = np.r_[2000, np.arange(2001, 2011), 2500]
    v = ae.Veinatge(origen, desti, minut)
    assert ae.context_positiu(v, 11, np.array([0, 11])) == ("a la finestra", "truncat")
    v2 = ae.Veinatge(origen[1:], desti[1:], minut[1:])
    assert v2.rang(0, 0, 2500, True) == 9


def test_parella_repetida_nomes_mira_minuts_anteriors():
    origen = np.array([1, 1, 1, 2, 1])
    desti = np.array([2, 2, 3, 1, 2])
    minut = np.array([10, 10, 5, 3, 20])
    assert ae.parella_repetida(origen, desti, minut, np.arange(5)).tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]


def test_el_veredicte_de_la_regla_z():
    assert ae.veredicte_z(10, 100, (0.1, 0.2), 0.9) == "massa pocs casos"
    assert ae.veredicte_z(40, 100, (0.1, 0.2), 0.6) == "explica la majoria"
    assert ae.veredicte_z(40, 100, (0.1, 0.2), 0.3) == "contribueix"
    assert ae.veredicte_z(40, 100, (-0.1, 0.2), 0.6) == "no contribueix"
    assert ae.veredicte_z(40, 100, (-0.3, -0.1), 0.6) == "va en sentit contrari"


def test_el_bootstrap_per_intents_es_determinista_i_detecta_la_diferencia():
    generador = np.random.default_rng(5)
    intent = np.repeat(np.arange(80), 5)
    actiu = intent < 40
    deficit = np.where(actiu, 0.5, 0.0) + generador.normal(0, 0.1, len(intent))
    a = ae.bootstrap_estrats(deficit, intent, actiu, ~actiu, repliques=200)
    b = ae.bootstrap_estrats(deficit, intent, actiu, ~actiu, repliques=200)
    assert np.array_equal(a, b)
    assert a[0] > 0.4 and a[1] < 0.6
    interval = ae.bootstrap_auc([np.full(50, 0.7), np.full(30, 0.9)], repliques=100)
    assert interval == pytest.approx([0.8, 0.8])


def test_les_combinacions_sumen_el_cost_dels_components():
    a = {
        "entrenament_s": 10.0,
        "entrenament_min_s": 9.0,
        "entrenament_max_s": 11.0,
        "us_fila": 1.0,
        "kg_co2": 0.1,
        "mb": 2.0,
        "llavors": 3,
    }
    b = {**a, "entrenament_s": 100.0, "us_fila": 50.0, "llavors": 2}
    s = cost_models.suma([a, b])
    assert s["entrenament_s"] == 110.0 and s["us_fila"] == 51.0 and s["llavors"] == 2
    assert cost_models.text_cerca([np.nan] * 3) == "sense cerca pròpia"
    assert cost_models.text_cerca([1.0, 2.0, 3.0]) == "cerca 6 s (F1=1 F2=2 F3=3)"


def test_l_especificacio_de_d24_es_estable():
    assert ae.signatura() == ae.signatura()
    assert ae.ESPECIFICACIO_D24["veins_primer_salt"] == 10
    assert set(ae.MODELS_Y) <= set(ae.MODELS)
