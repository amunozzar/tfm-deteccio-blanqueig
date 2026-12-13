"""Proves del Bloc 3a (esquemes de partició, mètriques d'ordenació i variables mínimes)."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from tfm_aml.avaluacio import esquemes, ordenacio
from tfm_aml.avaluacio.context import Context
from tfm_aml.variables import minimes


def context_sintetic(n: int = 4000, llavor: int = 0) -> Context:
    rng = np.random.default_rng(llavor)
    hores = np.sort(rng.uniform(0, 200, n))
    y = (rng.random(n) < 0.05).astype(np.int8)
    intent = np.where(y == 1, rng.integers(0, 40, n), -1)
    intent[(y == 1) & (rng.random(n) < 0.3)] = -1
    darrera = np.full(n, np.nan)
    for i in np.unique(intent[intent >= 0]):
        darrera[intent == i] = hores[intent == i].max()
    return Context(
        arrencada=24,
        variables=[],
        x=None,
        y=y,
        intent=intent,
        amb_intent=intent >= 0,
        darrera_hora_intent=darrera,
        hores=hores,
        ach=rng.random(n) < 0.3,
        univers=hores >= 24,
        es_entrenament=hores < 120,
        es_validacio=(hores >= 120) & (hores < 160),
        es_prova=hores >= 160,
        nucli=hores < 190,
        hora_final_entrenament=120.0,
        hora_final_validacio=160.0,
        hora_tall=190.0,
        alertes_per_fila=0.001,
        tipologia=np.full(n, -1, dtype=np.int16),
        noms_tipologies=[],
    )


# Esquemes de partició


def test_s1_es_cronologic_i_sense_arrencada():
    ctx = context_sintetic()
    entrenament, validacio = esquemes.particio_esquema("S1", 0, ctx, 0.0)
    assert ctx.hores[entrenament].min() >= 24
    assert ctx.hores[entrenament].max() < 120 <= ctx.hores[validacio].min()
    assert ctx.hores[validacio].max() < 160


def test_s4_no_separa_cap_intent_i_s2_conserva_la_proporcio_de_cada_classe():
    ctx = context_sintetic()
    entrenament, validacio = esquemes.particio_esquema("S4", 1, ctx, 0.7)
    intents_entrenament = set(ctx.intent[entrenament][ctx.intent[entrenament] >= 0])
    intents_validacio = set(ctx.intent[validacio][ctx.intent[validacio] >= 0])
    assert not intents_entrenament.intersection(intents_validacio)
    entrenament, validacio = esquemes.particio_esquema("S2", 1, ctx, 0.7)
    positius = ctx.y[entrenament].sum() / (ctx.y[entrenament].sum() + ctx.y[validacio].sum())
    assert abs(positius - 0.7) < 0.01


def test_s1sub_treu_tants_positius_amb_intent_com_la_purga():
    ctx = context_sintetic()
    s1, _ = esquemes.particio_esquema("S1", 0, ctx, 0.0)
    s1p, _ = esquemes.particio_esquema("S1p", 0, ctx, 0.0)
    sub, _ = esquemes.particio_esquema("S1sub", 0, ctx, 0.0)

    def amb_intent(index):
        return int(((ctx.y[index] == 1) & ctx.amb_intent[index]).sum())

    assert amb_intent(sub) == amb_intent(s1p) < amb_intent(s1)
    assert len(s1) - len(sub) == amb_intent(s1) - amb_intent(s1p)


def test_els_esquemes_son_reproduibles_amb_la_mateixa_llavor():
    ctx = context_sintetic()
    for esquema in ("S2", "S3", "S4", "S1sub"):
        a = esquemes.particio_esquema(esquema, 3, ctx, 0.7)
        b = esquemes.particio_esquema(esquema, 3, ctx, 0.7)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# Mètriques d'ordenació


def test_l_ap_amb_empats_coincideix_amb_scikit_learn():
    rng = np.random.default_rng(5)
    s = np.round(rng.random(3000), 2)
    y = (rng.random(3000) < 0.1 + 0.3 * s).astype(np.int8)
    assert abs(ordenacio.Ordenacio(s, y).ap() - average_precision_score(y, s)) < 1e-12


def test_l_ap_estandarditzada_a_la_propia_prevalenca_es_l_ap_crua():
    rng = np.random.default_rng(6)
    s = rng.random(2000)
    y = (rng.random(2000) < 0.05 + 0.2 * s).astype(np.int8)
    rang = ordenacio.Ordenacio(s, y)
    assert abs(rang.ap(float(y.mean())) - rang.ap()) < 1e-12


def test_els_positius_d_un_intent_comparteixen_cluster_i_els_negatius_van_per_hores():
    ctx = context_sintetic()
    index = np.arange(len(ctx.y))
    cl, es_positiu = ordenacio.clusters(index, ctx)
    for intent in np.unique(ctx.intent[ctx.intent >= 0])[:5]:
        assert len(np.unique(cl[ctx.intent == intent])) == 1
    negatius = ctx.y == 0
    hores = np.floor(ctx.hores[negatius]).astype(int)
    assert len(np.unique(cl[negatius])) == len(np.unique(hores))
    assert es_positiu[cl[ctx.y == 1]].all() and not es_positiu[cl[negatius]].any()


# Variables mínimes


def test_les_finestres_del_grup_2_exclouen_el_mateix_minut():
    inici = datetime(2022, 9, 1)
    taula = pl.DataFrame(
        {
            "id_transaccio": [0, 1, 2, 3],
            "timestamp": [inici, inici, inici + timedelta(minutes=30), inici + timedelta(hours=2)],
            "compte_origen": ["A", "A", "B", "A"],
            "compte_desti": ["B", "C", "A", "B"],
        }
    )
    resultat = minimes.historial(taula).sort("id_transaccio")
    assert resultat["g2_origen_sortides_1h"].to_list() == [0, 0, 0, 0]
    assert resultat["g2_origen_sortides_24h"].to_list() == [0, 0, 0, 2]
    assert resultat["g2_origen_entrades_1h"].to_list() == [0, 0, 1, 0]
    assert resultat["g2_desti_entrades_24h"].to_list() == [0, 0, 0, 1]


def test_l_ordre_de_les_variables_minimes_es_el_del_projecte_antic():
    assert minimes.VARIABLES[:2] == ["g1_log_import", "g1_format"]
    assert minimes.VARIABLES[8:12] == [
        "g2_origen_sortides_1h",
        "g2_origen_entrades_1h",
        "g2_desti_sortides_1h",
        "g2_desti_entrades_1h",
    ]
    assert len(minimes.VARIABLES) == 16
