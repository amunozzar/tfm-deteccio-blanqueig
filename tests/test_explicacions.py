"""Proves de l'explicabilitat de D25 (Bloc 9): avaluadors, pertorbacions i regles."""

import numpy as np
import polars as pl
import pytest

from tfm_aml.models import explicacions as ex

torch = pytest.importorskip("torch")


def grup1_aleatori(n, llavor=0):
    generador = np.random.default_rng(llavor)
    noms = ex.noms_grup1()
    x = generador.normal(size=(n, len(noms))).astype(np.float32)
    for nom in ("g1_moneda_diferent", "g1_mateix_banc", "g1_autobucle", "g1_import_rodo"):
        x[:, noms.index(nom)] = generador.integers(0, 2, n)
    x[:, noms.index("g1_format")] = generador.choice([0, 1, 3, 4], n)
    x[:, noms.index("g1_moneda_pagada")] = generador.integers(0, 3, n)
    return x, noms


def gnn_sintetica(model: str, n=3000, nodes=40, llavor=1):
    from tfm_aml.models import e5, e6, gnn
    from tfm_aml.models.graf_temporal import construeix
    from tfm_aml.models.reconstruccio_gnn import Entorn, arquitectura

    generador = np.random.default_rng(llavor)
    origen = generador.integers(0, nodes, n)
    desti = generador.integers(0, nodes, n)
    minut = np.sort(generador.integers(0, 4000, n))
    g = construeix(origen, desti, minut, "cpu")
    x, noms = grup1_aleatori(n)
    entrenament = np.arange(n // 2)
    xa = torch.as_tensor(e5.atributs_arestes(x, noms, entrenament))
    conf = gnn.Configuracio(ocult=8, veins=(3, 3))
    if model == "e5":
        dades = xa
    else:
        pe, ps = e6.calcula_ports(origen, desti, minut)
        dades = e6.dades_e6(xa, pe, ps)
    arq = arquitectura(model)
    xarxa = arq.fabrica(dades, conf, 0, "cpu")
    xarxa.eval()
    ent = Entorn(model, g, dades, conf, arq, xa)
    mapa = ex.mapa_grup1(x, noms, entrenament)
    referencia = ex.referencia_grup1(xa[entrenament].numpy(), mapa)
    return ex.Gnn(model, xarxa, ent, mapa, referencia, 0.0, 1.0), x, noms, xa


def test_el_mapa_del_grup1_coincideix_amb_els_atributs_de_les_gnn():
    from tfm_aml.models import e5

    x, noms = grup1_aleatori(500)
    entrenament = np.arange(300)
    xa = e5.atributs_arestes(x, noms, entrenament)
    mapa = ex.mapa_grup1(x, noms, entrenament)
    columnes = sorted(c for m in mapa.values() for c in m["columnes"])
    assert columnes == list(range(xa.shape[1]))
    m = mapa["g1_format"]
    for fila in range(20):
        codi = int(x[fila, noms.index("g1_format")])
        esperada = m["columnes"][int(np.flatnonzero(m["valors"] == codi)[0])]
        assert xa[fila, esperada] == 1.0
        assert xa[fila, m["columnes"]].sum() == 1.0
    referencia = ex.referencia_grup1(xa[entrenament], mapa)
    assert referencia["g1_format"].sum() == 1.0
    assert ex.indicador_format(mapa, "Cheque").sum() == 1.0


@pytest.mark.parametrize("model", ["e5", "e6"])
def test_la_gnn_sense_pertorbar_dona_el_logit_del_model(model):
    ev, *_ = gnn_sintetica(model)
    files = np.arange(2500, 2520)
    complets = ev.logit_files(files)
    for i, fila in enumerate(files):
        e = ev.prepara(int(fila))
        lg = ev.logits(e, [set(), set()], [False, False])
        assert lg[0] == pytest.approx(complets[i], abs=1e-5)
        assert lg[1] == pytest.approx(lg[0], abs=1e-6)


@pytest.mark.parametrize("model", ["e5", "e6"])
def test_treure_una_aresta_equival_a_posar_a_zero_la_seva_mascara(model):
    ev, *_ = gnn_sintetica(model)
    for fila in range(2600, 2620):
        e = ev.prepara(fila)
        if not len(e["arestes"]):
            continue
        a = int(e["arestes"][0])
        e1, e2 = ex.arestes_arbre(model, ev.ent.g, torch.as_tensor([fila]), ev.ent.conf)
        b = {k: v.clone() for k, v in e["b"].items()}
        b["m1"] = b["m1"] * (e1 != a).float()
        b["m2"] = b["m2"] * (e2 != a).float()
        with torch.no_grad():
            esperat = float(ev.xarxa(b)[0])
        obtingut = ev.logits(e, [{f"{ex.PREFIX_ARESTA}{a}"}], [False])[0]
        assert obtingut == pytest.approx(esperat, abs=1e-5)


def test_les_importancies_de_la_gnn_son_oclusions():
    ev, *_ = gnn_sintetica("e6")
    e = ev.prepara(2700)
    noms = ev.elements(e)
    imp = ev.importancies(e)
    assert len(imp) == len(noms)
    base = ev.logits(e, [set()], [False])[0]
    j = int(np.argmax(np.abs(imp)))
    sol = ev.logits(e, [{noms[j]}], [False])[0]
    assert imp[j] == pytest.approx(base - sol, abs=1e-6)


def test_el_contrafactual_canvia_el_format_de_la_transaccio():
    ev, x, noms, xa = gnn_sintetica("e5")
    e = ev.prepara(2800)
    base, contrafactual = ev.logits(e, [set(), set()], [False, True])
    columnes = ev.mapa["g1_format"]["columnes"]
    b = {k: v.clone() for k, v in e["b"].items()}
    b["objectiu"][0, columnes] = torch.as_tensor(ev.cheque)
    with torch.no_grad():
        esperat = float(ev.xarxa(b)[0])
    assert contrafactual == pytest.approx(esperat, abs=1e-5)


def test_l_arbre_treu_variables_i_aplica_el_contrafactual(monkeypatch):
    from tfm_aml.models import explicabilitat

    noms = ["g1_format", "a", "b"]
    x = np.array([[0.0, 2.0, 3.0], [3.0, 1.0, 1.0]], np.float32)
    pesos = np.array([1.0, 10.0, 100.0])
    monkeypatch.setattr(explicabilitat, "marges", lambda m, files, arbres: files @ pesos)
    ev = ex.Arbre("prova", None, 1, x, noms, np.array([5.0, 0.0, 0.0], np.float32), 0.0, 1.0)
    e = ev.prepara(0)
    lg = ev.logits(e, [set(), {"a"}, {"a", "b"}, set()], [False, False, False, True])
    assert lg.tolist() == [320.0, 300.0, 0.0, 323.0]


def test_el_resum_de_pertorbacio_llegeix_cada_bloc():
    n = 1 + len(ex.KS) + len(ex.KS) * ex.ATZAR + 1
    lg = np.zeros(n)
    lg[0] = 10.0
    lg[1 : 1 + len(ex.KS)] = [8.0, 6.0, 4.0, 2.0]
    lg[1 + len(ex.KS) :] = 9.0
    lg[-1] = 5.0
    r = ex.resum_pertorbacio(lg, tall=7.0, desviacio=2.0)
    assert r["caiguda_top1"] == 1.0 and r["caiguda_top10"] == 4.0
    assert r["caiguda_atzar5"] == 0.5 and r["viu_atzar5"] == 1.0
    assert r["viu_top1"] == 1.0 and r["viu_top3"] == 0.0
    assert r["caiguda_ach"] == 2.5 and r["viu_ach"] == 0.0


def test_les_quotes_sumen_u():
    noms = ["g1_format", "g2_origen_recencia", f"{ex.PREFIX_ARESTA}3", "gfpa_cicle_simple_2"]
    q = ex.quotes(noms, np.array([1.0, -1.0, 2.0, 0.0]), {"g2_origen_recencia": "G2 historial"})
    assert sum(q.values()) == pytest.approx(1.0)
    assert q["quota_context"] == 0.5 and q["quota_g1"] == 0.25


def test_la_coincidencia_compara_amb_l_esperanca_de_l_atzar():
    intent = np.array([-1, 7, 7, -1, 7, -1])
    arestes = np.array([0, 1, 2, 3, 4, 5])
    ordenades = np.array([1, 0, 2, 3, 5, 4])
    r = ex.coincidencia(ordenades, arestes, 7, intent, lambda a: np.isin(a, [1, 2]))
    assert r["precisio5"] == pytest.approx(2 / 5)
    assert r["esperat5"] == pytest.approx(3 / 6)
    assert r["encert1"] == 1.0 and r["n_intent_arbre"] == 3


def test_l_interval_es_determinista_i_agrupa_els_intents():
    valors = np.r_[np.ones(10), np.zeros(10)]
    grups = np.r_[np.zeros(10, int), np.arange(1, 11)]
    a = ex.interval_mitjana(valors, grups, repliques=200)
    assert a == ex.interval_mitjana(valors, grups, repliques=200)
    assert ex.interval_mitjana(np.ones(5), np.arange(5), repliques=50) == (1.0, 1.0)
    t = pl.DataFrame({"intent": [3, 3, -1, -1], "etiqueta": [1, 1, 0, 1]})
    assert ex.grups_bootstrap(t).tolist() == [3, 3, -3, -4]


def test_la_regla_ad_exigeix_prou_casos():
    poques = pl.DataFrame({"precisio5": [1.0] * 5, "esperat5": [0.1] * 5, "intent": range(5)})
    assert ex.regla_ad(poques, lambda _: None) == "massa pocs casos"
    moltes = pl.DataFrame(
        {"precisio5": [0.6] * 40, "esperat5": [0.1] * 40, "intent": list(range(40))}
    )
    assert ex.regla_ad(moltes, lambda _: None) == "sí"


class Fals:
    def __init__(self, noms, pesos, mitjana, desviacio):
        self.noms, self.pesos = noms, dict(zip(noms, pesos, strict=True))
        self.mitjana, self.desviacio = mitjana, desviacio

    def prepara(self, fila):
        return {"fila": fila}

    def elements(self, e):
        return self.noms

    def importancies(self, e):
        return np.array([self.pesos[n] for n in self.noms])

    def logits(self, e, conjunts, contrafactual):
        total = sum(self.pesos.values())
        return np.array([total - sum(self.pesos.get(n, 0.0) for n in c) for c in conjunts])


def test_la_combinacio_suma_les_importancies_escalades_i_combina_els_logits():
    a = Fals(["g1_format", "g2_x"], [2.0, 4.0], 1.0, 2.0)
    g = Fals(["g1_format", f"{ex.PREFIX_ARESTA}5"], [3.0, 6.0], 0.0, 3.0)
    c = ex.Combinacio("comb", a, g, 0.0, 1.0)
    e = c.prepara(0)
    assert c.elements(e) == ["g1_format", "g2_x", f"{ex.PREFIX_ARESTA}5"]
    assert c.importancies(e).tolist() == pytest.approx([2 / 4 + 3 / 6, 4 / 4, 6 / 6])
    lg = c.logits(e, [set(), {"g1_format"}], [False, False])
    assert lg[0] == pytest.approx(((6 - 1) / 2 + 9 / 3) / 2)
    assert lg[1] == pytest.approx(((4 - 1) / 2 + 6 / 3) / 2)


def test_la_diferencia_de_reconstruccio_es_la_de_les_probabilitats():
    from tfm_aml.models.reconstruccio_gnn import diferencia

    logits = np.array([-2.0, 0.0, 3.0], np.float32)
    desades = torch.sigmoid(torch.as_tensor(logits)).numpy()
    assert diferencia(logits, desades) == 0.0
    assert diferencia(logits, desades + 1e-3) == pytest.approx(1e-3, rel=1e-3)
