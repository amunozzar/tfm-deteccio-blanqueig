"""Proves del pas invers, dels ports i de l'E6 (Bloc 8)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tfm_aml.models import e6, gnn, gnn_multi  # noqa: E402
from tfm_aml.models.graf_temporal import (  # noqa: E402
    construeix,
    ports,
    ports_referencia,
    veins_referencia,
    veins_sortida,
)
from tfm_aml.variables.gfp import barreja  # noqa: E402


def graf_sintetic(n_nodes=200, n_arestes=12000, minuts=4000, llavor=0):
    generador = np.random.default_rng(llavor)
    minut = np.sort(generador.integers(0, minuts, n_arestes))
    return (
        generador.integers(0, n_nodes, n_arestes),
        generador.integers(0, n_nodes, n_arestes),
        minut,
    )


def test_els_veins_de_sortida_coincideixen_amb_la_referencia():
    origen, desti, minut = graf_sintetic()
    g = construeix(origen, desti, minut)
    generador = np.random.default_rng(1)
    nodes, talls = generador.integers(0, 200, 300), generador.integers(0, 4100, 300)
    arestes, grau = veins_sortida(g, torch.as_tensor(nodes), torch.as_tensor(talls), 6)
    for i in range(300):
        esperades, n = veins_referencia(origen, minut, nodes[i], talls[i], 6)
        assert np.array_equal(arestes[i].numpy(), esperades) and int(grau[i]) == n


def test_els_ports_coincideixen_amb_la_referencia():
    origen, desti, minut = graf_sintetic(n_nodes=40, n_arestes=4000, minuts=500)
    clau = barreja(np.arange(len(minut)))
    pe, ps = ports(origen, desti, minut, clau)
    for i in range(0, len(minut), 13):
        assert pe[i] == ports_referencia(desti, origen, minut, clau, i)
        assert ps[i] == ports_referencia(origen, desti, minut, clau, i)


def test_els_ports_no_depenen_del_mateix_minut_ni_del_futur():
    origen, desti, minut = graf_sintetic(n_nodes=40, n_arestes=4000, minuts=500)
    clau = barreja(np.arange(len(minut)))
    pe, ps = ports(origen, desti, minut, clau)
    tall = 250
    i = int(np.flatnonzero(minut == tall)[0])
    o, d = origen.copy(), desti.copy()
    canvi = (minut >= tall) & (np.arange(len(minut)) != i)
    generador = np.random.default_rng(5)
    o[canvi], d[canvi] = (
        generador.integers(0, 40, canvi.sum()),
        generador.integers(0, 40, canvi.sum()),
    )
    pe2, ps2 = ports(o, d, minut, clau)
    passat = minut < tall
    assert np.array_equal(pe[passat], pe2[passat]) and np.array_equal(ps[passat], ps2[passat])
    assert pe[i] == pe2[i] and ps[i] == ps2[i]


def test_la_puntuacio_de_l_e6_no_depen_del_futur():
    origen, desti, minut = graf_sintetic(n_nodes=80, n_arestes=8000, minuts=2000)
    xa = torch.as_tensor(np.random.default_rng(2).normal(size=(len(minut), 6)).astype(np.float32))
    linies = e6.comprova_invariancia(origen, desti, minut, xa, [1000, 1700])
    assert all(linia.startswith("[OK]") for linia in linies), linies


def test_el_lot_de_l_e6_i_els_identificadors_de_l_ego():
    origen, desti, minut = graf_sintetic()
    g = construeix(origen, desti, minut)
    pe, ps = ports(origen, desti, minut, barreja(np.arange(len(minut))))
    d = gnn_multi.DadesMulti.de(torch.zeros((len(minut), 5)), pe, ps)
    conf = gnn.Configuracio(veins=(4, 3))
    b = gnn_multi.lot_multi(g, d, torch.arange(500, 532), conf)
    assert b["n1"].shape == (64, 8, 4) and b["n2"].shape == (64, 8, 6, 4)
    assert b["a1"].shape == (64, 8, 7) and b["objectiu"].shape == (32, 7)
    assert bool((b["n0"][:32, 2] == 1).all()) and bool((b["n0"][32:, 3] == 1).all())
    assert bool((b["m2"] <= b["m1"].unsqueeze(-1)).all())
    assert e6.arquitectura_e6().fabrica(d, conf, 0, "cpu")(b).shape == (32,)


def test_l_e6_apren_un_ventall_de_sortida():
    generador = np.random.default_rng(0)
    n = 24000
    minut = np.sort(generador.integers(0, 3000, n))
    origen, desti = generador.integers(0, 1500, n), generador.integers(0, 1500, n)
    calents = generador.choice(1500, 15, replace=False)
    for i in range(0, n, 3):
        if generador.random() < 0.06:
            origen[i] = generador.choice(calents)
    y = np.isin(origen, calents).astype(np.int8)
    g = construeix(origen, desti, minut)
    pe, ps = ports(origen, desti, minut, barreja(np.arange(n)))
    d = gnn_multi.DadesMulti.de(
        torch.as_tensor(generador.normal(size=(n, 3)).astype(np.float32)), pe, ps
    )
    conf = gnn.Configuracio(ocult=32, taxa=3e-3, maxim_epoques=3, lot=512, veins=(5, 5))
    r = gnn.entrena(
        g, d, y, np.arange(16000), np.arange(16000, n), conf, 0, arq=e6.arquitectura_e6()
    )
    assert r["ap_validacio"] > 3 * y[16000:].mean()


def test_la_graella_de_d22():
    confs = e6.configuracions_e6()
    assert len(confs) == 8 and {c.pes_positius for c in confs} == {1.0}
    assert all(c.maxim_epoques == 10 and c.paciencia == 3 for c in confs)
    assert len(e6.signatura()) == 64
    assert set(e6.variants()) == {"e6", "e5b"}


def test_la_comparacio_d_historials():
    antic = [{"perdua": 0.5, "ap_validacio": 0.2}, {"perdua": 0.4, "ap_validacio": 0.3}]
    assert e6.compara_historials(antic, antic + [{"perdua": 0.3, "ap_validacio": 0.35}]) == 0.0
    assert e6.compara_historials(antic, antic[:1]) == float("inf")
    altre = [{"perdua": 0.5, "ap_validacio": 0.2}, {"perdua": 0.4, "ap_validacio": 0.31}]
    assert e6.compara_historials(antic, altre) > 1e-9
