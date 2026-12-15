"""Proves del graf temporal estricte i de l'E5 (Bloc 7)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tfm_aml.models import e5, gnn  # noqa: E402
from tfm_aml.models.graf_temporal import (  # noqa: E402
    FINESTRA_MINUTS,
    construeix,
    graus,
    veins_entrada,
    veins_referencia,
)


def graf_sintetic(n_nodes=300, n_arestes=20000, minuts=6000, llavor=0):
    generador = np.random.default_rng(llavor)
    minut = np.sort(generador.integers(0, minuts, n_arestes))
    origen = generador.integers(0, n_nodes, n_arestes)
    desti = generador.integers(0, n_nodes, n_arestes)
    return origen, desti, minut


def test_el_mostreig_coincideix_amb_la_referencia():
    origen, desti, minut = graf_sintetic()
    g = construeix(origen, desti, minut)
    generador = np.random.default_rng(1)
    nodes = generador.integers(0, 300, 400)
    talls = generador.integers(0, 6200, 400)
    arestes, grau = veins_entrada(g, torch.as_tensor(nodes), torch.as_tensor(talls), 7)
    _, sortida = graus(g, torch.as_tensor(nodes), torch.as_tensor(talls))
    for i in range(400):
        esperades, n = veins_referencia(desti, minut, nodes[i], talls[i], 7)
        assert np.array_equal(arestes[i].numpy(), esperades)
        assert int(grau[i]) == n
        assert int(sortida[i]) == veins_referencia(origen, minut, nodes[i], talls[i], 0)[1]


def test_mai_el_mateix_minut_ni_el_futur_ni_fora_de_la_finestra():
    origen, desti, minut = graf_sintetic()
    g = construeix(origen, desti, minut)
    objectius = torch.arange(len(minut))
    talls = g.minut[objectius]
    arestes, _ = veins_entrada(g, g.desti[objectius], talls, 10)
    valides = arestes >= 0
    m = g.minut[arestes.clamp(min=0)]
    assert bool((m[valides] < talls.unsqueeze(1).expand_as(m)[valides]).all())
    inferior = (talls.unsqueeze(1) - FINESTRA_MINUTS).expand_as(m)
    assert bool((m[valides] >= inferior[valides]).all())
    assert not bool((arestes == objectius.unsqueeze(1)).any())


def test_la_puntuacio_no_depen_del_futur():
    origen, desti, minut = graf_sintetic(n_nodes=100, n_arestes=15000, minuts=3000)
    g = construeix(origen, desti, minut)
    xa = torch.as_tensor(np.random.default_rng(2).normal(size=(len(minut), 6)).astype(np.float32))
    linies = e5.comprova_invariancia(g, xa, [1500, 2500])
    assert all(linia.startswith("[OK]") for linia in linies), linies


def test_el_lot_te_les_formes_esperades():
    origen, desti, minut = graf_sintetic()
    g = construeix(origen, desti, minut)
    xa = torch.zeros((len(minut), 5))
    conf = gnn.Configuracio(veins=(4, 3))
    b = gnn.lot(g, xa, torch.arange(100, 132), conf)
    assert b["n0"].shape == (64, 2) and b["n2"].shape == (64, 4, 3, 2)
    assert b["a1"].shape == (64, 4, 6) and b["a2"].shape == (64, 4, 3, 6)
    assert b["objectiu"].shape == (32, 5)
    assert bool((b["m2"] <= b["m1"].unsqueeze(-1)).all())
    model = gnn.nou_model(5, conf, 0, "cpu")
    assert model(b).shape == (32,)


def tasca_de_ventall(llavor=0):
    """Il·lícita si el destí és un dels comptes que concentren entrades (un ventall d'entrada):
    només es pot aprendre del graf, perquè els atributs de les arestes són soroll."""
    generador = np.random.default_rng(llavor)
    n = 30000
    minut = np.sort(generador.integers(0, 4000, n))
    origen = generador.integers(0, 2000, n)
    desti = generador.integers(0, 2000, n)
    calents = generador.choice(2000, 20, replace=False)
    for i in range(0, n, 3):
        if generador.random() < 0.05:
            desti[i] = generador.choice(calents)
    g = construeix(origen, desti, minut)
    return g, np.isin(desti, calents).astype(np.int8)


def test_l_e5_apren_un_patro_de_graf():
    g, y = tasca_de_ventall()
    xa = torch.as_tensor(np.random.default_rng(3).normal(size=(len(y), 4)).astype(np.float32))
    index = np.arange(len(y))
    conf = gnn.Configuracio(ocult=32, taxa=3e-3, maxim_epoques=3, lot=512, veins=(5, 5))
    r = gnn.entrena(g, xa, y, index[:20000], index[20000:], conf, 0)
    assert y[20000:].mean() < 0.1
    assert r["ap_validacio"] > 3 * y[20000:].mean()
    assert r["epoca"] >= 1 and len(r["historial"]) >= 1


def test_la_graella_de_d21():
    confs = e5.configuracions()
    assert len(confs) == 16
    assert len({(c.pes_positius, c.ocult, c.taxa, c.abandonament) for c in confs}) == 16
    assert {c.pes_positius for c in confs} == {1.0, 6.0}
    assert all(c.veins == (10, 10) and c.maxim_epoques == 8 for c in confs)
    assert len(e5.signatura()) == 64


def test_els_atributs_de_les_arestes_nomes_depenen_de_l_entrenament():
    from tfm_aml.models.logistica import columnes

    noms = columnes()
    generador = np.random.default_rng(4)
    x = generador.normal(size=(1000, len(noms))).astype(np.float32)
    for nom in ("g1_format", "g1_moneda_pagada"):
        x[:, noms.index(nom)] = generador.integers(0, 3, 1000)
    entrenament = np.arange(600)
    a = e5.atributs_arestes(x, noms, entrenament)
    x2 = x.copy()
    x2[600:] = x2[600:] * 10 + 5
    x2[600:, noms.index("g1_format")] = 7
    b = e5.atributs_arestes(x2, noms, entrenament)
    assert a.shape == b.shape
    assert np.array_equal(a[:600], b[:600])
    numeriques = a[entrenament, :4]
    assert np.allclose(numeriques.mean(axis=0), 0, atol=1e-5)
