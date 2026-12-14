"""Proves del motor de microlots i de la regla D9 amb dades sintètiques."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tfm_aml.variables import matriu
from tfm_aml.variables import microlots as ml
from tfm_aml.variables.sensibilitat_delta import decideix, espera_deteccio

T0 = datetime(2022, 9, 1, 0, 0)


def transaccions(n=500, comptes=20, llavor=3) -> pl.DataFrame:
    rng = np.random.default_rng(llavor)
    minuts = np.sort(rng.integers(0, 2 * 24 * 60, n))
    imports = rng.integers(1, 5000, n).astype(float)
    return pl.DataFrame(
        {
            "id_transaccio": pl.Series(range(n), dtype=pl.UInt32),
            "timestamp": [T0 + timedelta(minutes=int(m)) for m in minuts],
            "compte_origen": [f"c{x}" for x in rng.integers(comptes, size=n)],
            "compte_desti": [f"c{x}" for x in rng.integers(comptes, size=n)],
            "payment_format": rng.choice(["ACH", "Wire", "Cash"], n).tolist(),
            "payment_currency": ["US Dollar"] * n,
            "moneda_diferent": [False] * n,
            "mateix_banc": rng.integers(0, 2, n).astype(bool).tolist(),
            "autobucle": [False] * n,
            "log_import": np.log10(imports).tolist(),
            "amount_paid": imports.tolist(),
            "import_pagat_usd": imports.tolist(),
            "import_rebut_usd": imports.tolist(),
        }
    )


@pytest.mark.parametrize("delta", ml.DELTAS)
def test_el_servei_reprodueix_la_matriu_per_lots(delta):
    taula = transaccions()
    fora = ml.construeix_per_lots(taula, ("1h", "6h"), delta)
    servei = ml.serveix(taula, ("1h", "6h"), delta)
    ordre = np.argsort(servei["id_transaccio"], kind="stable")
    x_fora = fora.drop("id_transaccio").to_numpy()
    assert np.array_equal(x_fora, servei["X"][ordre], equal_nan=True)


def test_delta_de_60_s_coincideix_amb_la_matriu_del_bloc_4a():
    taula = transaccions()
    a = ml.construeix_per_lots(taula, ("1h", "24h"), 60)
    b = matriu.construeix(taula, ("1h", "24h"))
    for c in a.columns:
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c


def test_deltas_no_valids():
    for delta in (30, 90, 7 * 60):
        with pytest.raises(ValueError):
            ml.comprova_delta(delta)


def test_espera_fins_al_tancament_del_lot():
    assert espera_deteccio([0, 60, 840], 900).tolist() == [900, 840, 60]


def test_la_regla_d9_s_atura_al_primer_delta_no_admissible():
    def resum(recall, lift):
        return {
            "recall240": {"mitjana": recall, "desviacio": 0.01},
            "lift": {"mitjana": lift, "desviacio": 1.0},
        }

    r = {60: resum(0.23, 200), 300: resum(0.24, 205), 900: resum(0.20, 195), 3600: resum(0.23, 200)}
    decisio = decideix(r)
    assert decisio["operacio"] == 300
    assert decisio["admissibles"] == {60: True, 300: True, 900: False, 3600: True}
