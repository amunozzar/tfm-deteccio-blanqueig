"""Proves de les ablacions i de les combinacions de D23 (Bloc 8c)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tfm_aml.models import complements_e6, gnn, gnn_multi  # noqa: E402
from tfm_aml.models.graf_temporal import construeix, ports  # noqa: E402
from tfm_aml.variables.gfp import barreja  # noqa: E402


def lot_i_dades():
    generador = np.random.default_rng(0)
    n = 6000
    minut = np.sort(generador.integers(0, 2000, n))
    origen, desti = generador.integers(0, 100, n), generador.integers(0, 100, n)
    g = construeix(origen, desti, minut)
    pe, ps = ports(origen, desti, minut, barreja(np.arange(n)))
    xa = torch.as_tensor(generador.normal(size=(n, 4)).astype(np.float32))
    d = gnn_multi.DadesMulti.de(xa, pe, ps)
    conf = gnn.Configuracio(veins=(4, 3))
    return g, d, conf, torch.arange(3000, 3064)


def test_cada_ablacio_treu_nomes_la_seva_part():
    g, d, conf, obj = lot_i_dades()
    base = gnn_multi.lot_multi(g, d, obj, conf)
    invers = gnn_multi.lot_ablacio("invers", g, d, obj, conf)
    assert float(invers["m1"][..., 4:].sum()) == 0 and float(invers["m2"][..., 3:].sum()) == 0
    assert torch.equal(invers["m1"][..., :4], base["m1"][..., :4])
    ego = gnn_multi.lot_ablacio("ego", g, d, obj, conf)
    assert float(ego["n0"][..., 2:].abs().sum()) == 0 and torch.equal(ego["a1"], base["a1"])
    p = gnn_multi.lot_ablacio("ports", g, d, obj, conf)
    assert float(p["a1"][..., -1].abs().sum()) == 0 and float(p["objectiu"][..., -2:].sum()) == 0
    assert torch.equal(p["n1"], base["n1"])
    with pytest.raises(ValueError):
        gnn_multi.aplica_ablacio(dict(base), "res")


def test_la_inicialitzacio_de_les_ablacions_es_la_de_l_e6():
    g, d, conf, obj = lot_i_dades()
    complet = gnn_multi.fabrica_e6(d, conf, 0, "cpu")
    for ablacio in complements_e6.ABLACIONS:
        arq = gnn_multi.arquitectura_ablacio(ablacio)
        model = arq.fabrica(d, conf, 0, "cpu")
        for a, b in zip(complet.parameters(), model.parameters(), strict=True):
            assert torch.equal(a, b)
        sortida = model(arq.fes_lot(g, d, obj, conf))
        assert sortida.shape == (64,)
        assert not torch.equal(sortida, complet(gnn_multi.lot_multi(g, d, obj, conf)))
    assert complements_e6.ABLACIONS == gnn_multi.ABLACIONS


def test_la_combinacio_estandarditza_amb_la_validacio():
    generador = np.random.default_rng(1)
    a = {"validacio": generador.random(500), "prova": generador.random(300)}
    b = {"validacio": generador.random(500), "prova": generador.random(300), "tram": np.ones(5)}
    c = complements_e6.combina_vectors(a, b)
    assert set(c) == {"validacio", "prova"}
    assert abs(c["validacio"].mean()) < 1e-9
    a2 = {k: v**2 for k, v in a.items()}
    c2 = complements_e6.combina_vectors(a2, b)
    assert c2["prova"].shape == (300,)


def test_les_regles_de_d23():
    def fam(punts):
        return {"mitjana": float(np.mean(punts)), "soroll": max(punts) - min(punts), "punts": punts}

    families = {
        "e4_s6": fam([0.48, 0.49, 0.47]),
        "e4_gfp_alea": fam([0.53, 0.54, 0.52]),
        "e6": fam([0.44, 0.45, 0.43]),
        "comb_s6_e6": fam([0.52, 0.53, 0.51]),
        "comb_alea_e6": fam([0.535, 0.545, 0.525]),
    }
    r, linies = complements_e6.regles_combinacions(families)
    assert r["D23 regla T"] == "millor" and r["D23 regla U"] == "millor"
    assert r["D23 regla V"] is None and len(linies) == 3
    r, linies = complements_e6.regla_ablacions(
        families["e6"], {"invers": 0.30, "ego": 0.44, "ports": 0.47}
    )
    assert r["D23 regla W invers"] == "aporta"
    assert r["D23 regla W ego"] == "no es distingeix"
    assert r["D23 regla W ports"] == "perjudica"
    assert len(complements_e6.signatura()) == 64
