"""Proves de l'E0 (motor de regles) i de l'E1 (regressió logística) amb dades sintètiques."""

import copy
import json

import numpy as np
import polars as pl
import pytest

from tfm_aml.models import logistica, regles
from tfm_aml.registre import llegeix


def especificacio_petita() -> dict:
    return {
        "versio": 1,
        "estat": "especificacio",
        "regles": [
            {
                "id": "R1",
                "nom": "import_alt",
                "senyal": "Import alt.",
                "pes": 1,
                "totes": [{"columna": "import_pagat_usd", "op": ">=", "q": 0.9}],
            },
            {
                "id": "R2",
                "nom": "canal",
                "senyal": "Canal de risc.",
                "pes": 1,
                "alguna": [{"columna": "payment_format", "en": ["Cash"]}],
            },
        ],
    }


def taula_petita() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "import_pagat_usd": [float(i) for i in range(1, 11)] + [float("nan")],
            "payment_format": ["ACH"] * 9 + ["Cash", "Cash"],
        }
    )


def test_el_quantil_es_un_valor_observat_i_el_nan_no_activa():
    ajustada = regles.ajusta(especificacio_petita(), taula_petita(), dies=1.0)
    assert ajustada["regles"][0]["totes"][0]["valor"] == 10.0
    activacions = regles.activa(taula_petita(), ajustada)
    assert activacions[:, 0].tolist() == [False] * 9 + [True, False]
    assert regles.puntua(activacions, ajustada).tolist()[-2:] == [2.0, 1.0]
    assert ajustada["resum_ajust"]["unio"]["activacions"] == 2


def test_el_reajust_d_una_especificacio_ajustada_dona_la_mateixa_signatura():
    ajustada = regles.ajusta(especificacio_petita(), taula_petita(), dies=1.0)
    ajustada["signatura"] = regles.signatura(ajustada)
    reajust = regles.ajusta(regles.sense_ajust(ajustada), taula_petita(), dies=1.0)
    assert regles.signatura(reajust) == ajustada["signatura"]
    canviada = copy.deepcopy(ajustada)
    canviada["regles"][0]["totes"][0]["valor"] = 9.0
    assert regles.signatura(canviada) != ajustada["signatura"]


def test_cap_regla_no_pot_fer_servir_l_etiqueta():
    especificacio = especificacio_petita()
    especificacio["regles"][0]["totes"][0]["columna"] = "is_laundering"
    assert any("no es pot fer servir" in p for p in regles.valida(especificacio))


def test_el_fitxer_de_regles_es_el_registrat_a_d10():
    especificacio = regles.carrega()
    assert regles.problemes_ajust(especificacio)[0] == []
    d10 = [e for e in llegeix() if e["id"] == "D10"]
    assert d10 and especificacio["signatura"] in json.dumps(d10[0], ensure_ascii=False)
    assert [r["id"] for r in especificacio["regles"]] == ["R1", "R2", "R3", "R4", "R5", "R6"]


def test_la_logistica_tria_la_c_amb_la_validacio_i_desempata_per_la_mes_petita():
    assert logistica.millor([{"ap_validacio": 0.2, "C": 1.0}, {"ap_validacio": 0.2, "C": 0.1}]) == 1
    rng = np.random.default_rng(0)
    n = 2000
    x = np.column_stack(
        [
            rng.normal(size=n),
            rng.normal(size=n),
            rng.normal(size=n),
            rng.normal(size=n),
            rng.integers(0, 2, n),
            rng.integers(0, 2, n),
            rng.integers(0, 2, n),
            rng.integers(0, 2, n),
            rng.integers(0, 4, n),
            rng.integers(0, 3, n),
        ]
    ).astype(np.float32)
    noms = list(logistica.NUMERIQUES + logistica.BINARIES + logistica.CATEGORIQUES)
    y = (x[:, 0] + rng.normal(size=n) > 1.5).astype(int)
    r = logistica.tria(x[:1500], y[:1500], x[1500:], y[1500:], noms=noms)
    assert r["C"] in logistica.GRAELLA_C and r["convergit"]
    assert len(r["graella"]) == 3 and r["s_validacio"].shape == (500,)


def test_la_logistica_no_admet_variables_fora_del_grup_1():
    with pytest.raises(ValueError):
        logistica.construeix(1.0, ["g2_origen_sortides_1h"])


def test_l_escala_veu_10_42_i_50_variables_en_l_ordre_de_la_matriu():
    from tfm_aml.models import gbdt
    from tfm_aml.variables.matriu import columnes_variables

    totes = columnes_variables(gbdt.FINESTRES)
    assert [len(gbdt.columnes(m)) for m in gbdt.MODELS] == [10, 42, 50]
    assert gbdt.columnes("e4") == totes
    assert gbdt.columnes("e3") == totes[:42]


def test_l_especificacio_de_l_escala_es_la_registrada_a_d11():
    from tfm_aml.models import gbdt

    d11 = [e for e in llegeix() if e["id"] == "D11"]
    assert d11 and gbdt.signatura() in json.dumps(d11[0], ensure_ascii=False)
    assert gbdt.dins_espai(gbdt.ESPECIFICACIO["partida"])


def test_un_estudi_curt_a_la_cpu_comenca_per_la_configuracio_de_partida():
    from tfm_aml.models import gbdt

    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 4)).astype(np.float32)
    y = (x[:, 0] + rng.normal(size=3000) > 2.0).astype(int)
    r = gbdt.ajusta(x[:2000], y[:2000], x[2000:], y[2000:], proves=3, dispositiu="cpu")
    assert r["proves"] == 3 and r["files_proves"][0]["max_depth"] == 6
    assert r["ap_validacio"] >= r["ap_partida"]
    s = gbdt.reajusta(x[:2000], y[:2000], x[2000:], y[2000:], r["parametres"], 1, "cpu")
    assert s["arbres"] >= 1 and s["s_validacio"].shape == (1000,)


def test_les_variants_treuen_les_variables_previstes():
    from tfm_aml.models import variants

    assert len(variants.columnes("e3", "s1")) == 34
    assert len(variants.columnes("e4", "s1")) == 38
    assert len(variants.columnes("e4", "s4")) == 46
    assert len(variants.columnes("e4", "s5")) == 42
    assert variants.columnes("e4", "s2") == variants.columnes("e4", "s3")
    with pytest.raises(ValueError):
        variants.nom_model("e3", "s4")


def test_les_especificacions_de_d12_a_d14_son_les_registrades():
    from tfm_aml.models import gbdt, variants

    for decisio, especificacio in variants.DECISIONS.items():
        entrada = [e for e in llegeix() if e["id"] == decisio]
        assert entrada and gbdt.signatura(especificacio) in json.dumps(
            entrada[0], ensure_ascii=False
        )
    assert variants.descripcio("e3", "s3")["mode"] == "reajust"
    assert variants.descripcio("e4", "s2")["espai"]["max_depth"]["maxim"] == 12


def test_el_diagnostic_de_l_escala_admet_les_variants():
    from tfm_aml.models import paritat

    noms = paritat.models_diagnostic()
    assert {"e2", "e3", "e4", "e3_s1", "e4_s2", "e4_s5"} <= set(noms)
    columnes, variant = paritat.resol_model("e4_s2")
    assert len(columnes) == 50 and variant["mode"] == "ajust" and variant["espai"] is not None
    columnes, variant = paritat.resol_model("e4")
    assert len(columnes) == 50 and variant == {}


def test_l_excepcio_de_d18_nomes_afecta_e4_s2_i_te_un_limit():
    from tfm_aml.models import paritat

    vells = {0: 0.42, 1: 0.41, 2: 0.42}
    nous = {0: 0.40, 1: 0.395, 2: 0.40}
    assert paritat.regla_r2_estudi("e4_s2", nous, vells)[0] == "AVÍS"
    assert paritat.regla_r2_estudi("e4_s1", nous, vells)[0] is False
    lluny = {0: 0.30, 1: 0.295, 2: 0.30}
    assert paritat.regla_r2_estudi("e4_s2", lluny, vells)[0] is False
    assert paritat.regla_r2_estudi("e4_s2", vells, vells)[0] is True
