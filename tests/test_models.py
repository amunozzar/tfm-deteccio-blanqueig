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
