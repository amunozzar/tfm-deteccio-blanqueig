"""Proves de la plataforma en flux de D26 (Bloc 10a): atributs, ports i E6 incrementals."""

import numpy as np
import pytest

from tfm_aml.plataforma import gnn_flux as gf
from tfm_aml.plataforma import replica as rp

torch = pytest.importorskip("torch")


def grup1(n, llavor=0):
    from tfm_aml.models.logistica import columnes

    generador = np.random.default_rng(llavor)
    noms = columnes()
    x = generador.normal(size=(n, len(noms))).astype(np.float32)
    for nom in ("g1_moneda_diferent", "g1_mateix_banc", "g1_autobucle", "g1_import_rodo"):
        x[:, noms.index(nom)] = generador.integers(0, 2, n)
    x[:, noms.index("g1_format")] = generador.choice([0, 1, 3, 4], n)
    x[:, noms.index("g1_moneda_pagada")] = generador.integers(0, 3, n)
    x[generador.random(n) < 0.05, noms.index("g1_log_import")] = np.nan
    return x, noms


def graf_aleatori(n=2500, nodes=30, minuts=3000, llavor=2):
    generador = np.random.default_rng(llavor)
    minut = np.sort(generador.integers(0, minuts, n))
    return generador.integers(0, nodes, n), generador.integers(0, nodes, n), minut


def test_els_atributs_congelats_son_els_de_l_e1():
    from tfm_aml.models.e5 import atributs_arestes

    x, noms = grup1(800)
    entrenament = np.arange(500)
    estat = gf.ajusta_atributs(x, noms, entrenament)
    assert np.array_equal(
        gf.aplica_atributs(x, noms, estat), atributs_arestes(x, noms, entrenament)
    )
    assert gf.aplica_atributs(x[:0], noms, estat).shape[0] == 0


def test_els_ports_incrementals_son_els_de_fora_de_linia():
    from tfm_aml.models.graf_temporal import ports
    from tfm_aml.variables.gfp import barreja

    origen, desti, minut = graf_aleatori(n=3000, nodes=12, minuts=400)
    clau = barreja(np.arange(len(minut)))
    pe, ps = ports(origen, desti, minut, clau)
    entrada, sortida = gf.Ports(), gf.Ports()
    fe, fs = np.empty_like(pe), np.empty_like(ps)
    for m in np.unique(minut):
        i = np.flatnonzero(minut == m)
        fe[i] = entrada.calcula(desti[i], origen[i])
        fs[i] = sortida.calcula(origen[i], desti[i])
        entrada.actualitza(desti[i], origen[i], clau[i])
        sortida.actualitza(origen[i], desti[i], clau[i])
    assert np.array_equal(fe, pe) and np.array_equal(fs, ps)


def test_l_e6_en_flux_dona_els_logits_de_fora_de_linia():
    from tfm_aml.models import e6, gnn
    from tfm_aml.models.graf_temporal import construeix
    from tfm_aml.models.reconstruccio_gnn import Entorn, logits

    origen, desti, minut = graf_aleatori()
    x, noms = grup1(len(minut))
    entrenament = np.arange(1200)
    estat = gf.ajusta_atributs(x, noms, entrenament)
    xa = torch.as_tensor(gf.aplica_atributs(x, noms, estat))
    pe, ps = e6.calcula_ports(origen, desti, minut)
    dades = e6.dades_e6(xa, pe, ps)
    conf = gnn.Configuracio(ocult=8, veins=(3, 3), finestra=300)
    arq = e6.arquitectura_e6()
    xarxa = arq.fabrica(dades, conf, 0, "cpu")
    xarxa.eval()
    g = construeix(origen, desti, minut, "cpu")
    fora = logits(xarxa, Entorn("e6", g, dades, conf, arq, xa), np.arange(len(minut)))
    servei = gf.EstatGnn(xarxa, conf, arq, estat, noms, "cpu")
    flux = np.empty(len(minut), np.float32)
    for m in np.unique(minut):
        i = np.flatnonzero(minut == m)
        servei.prepara(i, [f"c{a}" for a in origen[i]], [f"c{a}" for a in desti[i]], m, x[i])
        flux[i] = servei.logits()
        servei.actualitza()
    assert np.allclose(flux, fora, atol=1e-5)


def test_la_memoria_nomes_guarda_la_finestra():
    estat = {"numeriques": {}, "categoriques": {}}
    servei = gf.EstatGnn(None, None, None, estat, [], "cpu")
    for m in (0, 10, 2000):
        servei.pendent = {
            "minut": m,
            "origen": np.array([0]),
            "desti": np.array([1]),
            "clau": np.array([m], np.uint64),
            "xa": np.zeros((1, 0), np.float32),
            "port_entrada": np.ones(1, np.int64),
            "port_sortida": np.ones(1, np.int64),
            "ids": np.array([m]),
        }
        servei.actualitza()
    assert [b[0] for b in servei.memoria] == [2000]


def test_la_combinacio_es_la_de_d23():
    from tfm_aml.models.complements_e6 import combina_vectors

    generador = np.random.default_rng(3)
    a = {k: generador.random(50).astype(np.float32) for k in ("validacio", "prova")}
    b = {k: generador.random(50).astype(np.float32) for k in ("validacio", "prova")}
    esperat = combina_vectors(a, b)["prova"]
    lv = {k: rp.logit_f32(v["validacio"]) for k, v in (("a", a), ("b", b))}
    man = {
        rp.SERVIT: {
            "e4_s6": {"mitjana": lv["a"].mean(), "desviacio": lv["a"].std()},
            "e6": {"mitjana": lv["b"].mean(), "desviacio": lv["b"].std()},
        }
    }
    assert np.allclose(rp.combina(a["prova"], b["prova"], man), esperat, atol=1e-12)


def test_paritat_i_metriques():
    y = np.array([1, 0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.05])
    m = rp.metriques(s, y, 0.5, 1.0, 0.4)
    assert m["alertes"] == 2 and m["encerts"] == 1 and m["recall"] == 0.5
    r = {"e4_s6": s.astype(np.float32), rp.SERVIT: s}
    desades = {"e4_s6": s.astype(np.float32), rp.SERVIT: s + np.array([0, 0, 0.5, 0, 0])}
    p = rp.paritat(r, desades, {rp.SERVIT: 0.5})
    assert p["e4_s6"]["correcta"]
    assert not p[rp.SERVIT]["correcta"] and p[rp.SERVIT]["decisions_diferents"] == 1


def test_latencia_per_model():
    lots = [{"files": 10, **dict.fromkeys(rp.ETAPES, 0.001)} for _ in range(5)]
    lat = rp.latencia(lots, np.full(50, 30.0), ["e4_s6", "e6", rp.SERVIT])
    assert lat["model_ms_lot"]["e6"]["p50"] == pytest.approx(2.0)
    assert lat["model_us_transaccio"][rp.SERVIT] == pytest.approx(600.0)
    assert lat["decisio_p95_s"] == pytest.approx(30.007)
