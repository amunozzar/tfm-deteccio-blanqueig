"""Proves del Bloc 3b (mètriques del protocol, llindars, agregació, plecs i signatura)."""

from datetime import datetime

import numpy as np
from sklearn.metrics import average_precision_score

from tfm_aml.avaluacio import metriques, plecs, protocol


def dades(n: int = 5000, llavor: int = 1, decimals: int = 3):
    rng = np.random.default_rng(llavor)
    s = np.round(rng.random(n), decimals)
    y = (rng.random(n) < 0.02 + 0.2 * s).astype(np.int8)
    return s, y


def test_ap_i_ap_estandarditzada():
    s, y = dades()
    resultat = metriques.Puntuacions(s, y).estadistics(pi_ref=float(y.mean()))
    assert abs(resultat["ap"] - average_precision_score(y, s)) < 1e-12
    assert abs(resultat["ap_std"] - resultat["ap"]) < 1e-12


def test_el_pressupost_reparteix_el_credit_d_un_grup_d_empat():
    # Quatre files empatades amb dos positius i dues alertes: 1 positiu esperat.
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    y = np.array([0, 1, 1, 0, 0, 0])
    resultat = metriques.Puntuacions(s, y).estadistics(dies=3 / 240, pressupostos=(240,), raons=())
    assert resultat["k240"] == 3
    assert abs(resultat["recall240"] - 0.5) < 1e-12
    assert abs(resultat["precisio240"] - 1 / 3) < 1e-12


def test_el_pressupost_sense_empats_coincideix_amb_les_primeres_k_files():
    s, y = dades(decimals=12)
    resultat = metriques.Puntuacions(s, y).estadistics(dies=1.0, pressupostos=(240,), raons=())
    primeres = np.argsort(-s, kind="stable")[:240]
    assert abs(resultat["recall240"] - y[primeres].sum() / y.sum()) < 1e-12


def test_el_llindar_de_cost_es_el_minim_de_la_forca_bruta():
    s, y = dades(n=800)
    for rao in (10, 100):
        llindar = metriques.llindar_cost(s, y, rao)
        candidats = np.r_[np.inf, np.unique(s)]
        costos = [
            rao * (y[s < c].sum() if np.isfinite(c) else y.sum()) + ((s >= c) & (y == 0)).sum()
            for c in candidats
        ]
        assert min(costos) == costos[list(candidats).index(llindar)]


def test_el_llindar_de_pressupost_dona_k_alertes_a_la_validacio():
    s, _ = dades(decimals=12)
    llindar = metriques.llindar_pressupost(s, 40 / 24, 240)
    assert (s >= llindar).sum() == metriques.n_alertes(40 / 24, 240, len(s)) == 400


def test_l_agregacio_suma_recomptes_fa_la_mitjana_i_pondera_el_recall_per_tipus():
    a = {
        "n": 10.0,
        "positius": 2.0,
        "ap": 0.2,
        "k240": 3.0,
        "positius_amb_intent": 1.0,
        "recall240_amb_intent": 1.0,
    }
    b = {
        "n": 30.0,
        "positius": 6.0,
        "ap": 0.4,
        "k240": 5.0,
        "positius_amb_intent": 3.0,
        "recall240_amb_intent": 0.0,
    }
    resultat = metriques.agrega([a, b])
    assert resultat["n"] == 40 and resultat["k240"] == 8
    assert abs(resultat["ap"] - 0.3) < 1e-12
    assert abs(resultat["recall240_amb_intent"] - 0.25) < 1e-12
    assert abs(resultat["prevalenca"] - 0.2) < 1e-12


def test_els_talls_d_esborrany_son_els_del_protocol_antic():
    talls = plecs.talls_esborrany(datetime(2022, 9, 11), 3, 40, 40)
    assert [
        (t["nom"], t["final_entrenament"], t["final_validacio"], t["final_prova"]) for t in talls
    ] == [
        ("F1", "2022-09-04 08:00", "2022-09-06 00:00", "2022-09-07 16:00"),
        ("F2", "2022-09-06 00:00", "2022-09-07 16:00", "2022-09-09 08:00"),
        ("F3", "2022-09-07 16:00", "2022-09-09 08:00", "2022-09-11 00:00"),
    ]


def test_la_signatura_canvia_amb_qualsevol_valor_i_no_amb_l_ordre():
    a = {"x": 1, "y": {"z": [1, 2]}}
    b = {"y": {"z": [1, 2]}, "x": 1}
    assert protocol.signatura(a) == protocol.signatura(b)
    assert protocol.signatura(a) != protocol.signatura({"x": 2, "y": {"z": [1, 2]}})


def test_noms_nous_de_les_metriques_antigues():
    from tfm_aml.avaluacio.paritat import metrica_nova

    assert metrica_nova("rec240_typ_FAN-IN") == "recall240_tipologia_FAN-IN"
    assert metrica_nova("rec1000_untyped") == "recall1000_sense_intent"
    assert metrica_nova("recn240") == "recall_normalitzat240"
    assert metrica_nova("costk_r100") == "cost_capacitat_r100"
    assert metrica_nova("costrel_r10") == "cost_relatiu_r10"
    assert metrica_nova("alerts_day_r50") == "alertes_dia_r50"
    assert metrica_nova("npos_typ_STACK") == "positius_tipologia_STACK"
    assert metrica_nova("thrk_prec") == "llindar_capacitat_precisio"
    assert metrica_nova("ap_std") == "ap_std"


def test_la_referencia_aleatoria_es_reproduible_per_llavor_i_plec():
    a = np.random.default_rng([0, 2]).random(5)
    b = np.random.default_rng([0, 2]).random(5)
    c = np.random.default_rng([1, 2]).random(5)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
