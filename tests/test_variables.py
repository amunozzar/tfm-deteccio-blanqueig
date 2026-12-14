"""Proves de les variables del Bloc 4a amb dades sintètiques petites."""

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from tfm_aml.variables import comportament, especificacio, families, fuites, graf, matriu
from tfm_aml.variables.finestres import seleccio_greedy
from tfm_aml.variables.transaccionals import transaccionals

T0 = datetime(2022, 9, 1, 0, 0)


def transaccions(files) -> pl.DataFrame:
    """files: (minut, origen, destí, import en dòlars)."""
    return pl.DataFrame(
        {
            "id_transaccio": pl.Series(range(len(files)), dtype=pl.UInt32),
            "timestamp": [T0 + timedelta(minutes=m) for m, _, _, _ in files],
            "compte_origen": [a for _, a, _, _ in files],
            "compte_desti": [b for _, _, b, _ in files],
            "import_pagat_usd": [float(x) for _, _, _, x in files],
            "import_rebut_usd": [float(x) for _, _, _, x in files],
        }
    )


def aleatories(n=600, comptes=25, llavor=7) -> pl.DataFrame:
    rng = np.random.default_rng(llavor)
    minuts = np.sort(rng.integers(0, 3 * 24 * 60, n))
    files = [
        (
            int(m),
            f"c{rng.integers(comptes)}",
            f"c{rng.integers(comptes)}",
            float(rng.integers(1, 5000)),
        )
        for m in minuts
    ]
    return transaccions(files)


def test_import_rodo_i_diferencia_d_import():
    taula = pl.DataFrame(
        {
            "id_transaccio": [0, 1],
            "timestamp": [T0, T0],
            "payment_format": ["ACH", "Wire"],
            "payment_currency": ["US Dollar", "Euro"],
            "moneda_diferent": [False, True],
            "mateix_banc": [True, False],
            "autobucle": [False, False],
            "log_import": [3.0, 2.0],
            "amount_paid": [1000.0, 123.45],
            "import_pagat_usd": [1000.0, 100.0],
            "import_rebut_usd": [1000.0, 0.0],
        }
    )
    resultat = transaccionals(taula, ["g1_import_rodo", "g1_log_diferencia_import"])
    assert resultat["g1_import_rodo"].to_list() == [1.0, 0.0]
    assert resultat["g1_log_diferencia_import"].to_list() == [0.0, 0.0]


def test_el_mateix_minut_no_es_veu_i_la_finestra_es_tancada_per_l_esquerra():
    taula = transaccions(
        [(0, "a", "b", 10), (0, "a", "c", 10), (60, "a", "d", 10), (61, "a", "e", 10)]
    )
    resultat = comportament.comportament(taula, ("1h",)).sort("id_transaccio")
    # Les dues del minut 0 no es veuen entre elles; la del minut 60 veu les dues del minut 0
    # (fa exactament una hora, dins de [t - 1 h, t)); la del minut 61 ja no les veu.
    assert resultat["g2_origen_sortides_1h"].to_list() == [0.0, 0.0, 2.0, 1.0]
    assert math.isnan(resultat["g2_origen_recencia"][0])
    assert resultat["g2_origen_recencia"][3] == pytest.approx(math.log10(61.0))


def test_el_grup_2_no_canvia_en_esborrar_el_futur():
    taula = aleatories()
    tall = T0 + timedelta(hours=40)
    completa = comportament.comportament(taula, ("1h", "24h"))
    tallada = comportament.comportament(taula.filter(pl.col("timestamp") <= tall), ("1h", "24h"))
    comuna = completa.join(tallada.select("id_transaccio"), on="id_transaccio").sort(
        "id_transaccio"
    )
    for c in tallada.columns:
        assert np.array_equal(comuna[c].to_numpy(), tallada[c].to_numpy(), equal_nan=True), c


def test_cicles_de_longitud_2_i_3():
    taula = transaccions([(0, "a", "b", 1), (5, "b", "c", 1), (10, "c", "a", 1), (20, "b", "a", 1)])
    resultat = graf.calcula_graf(taula).sort("id_transaccio")
    # La transacció 3 (b cap a a) tanca el cicle a, b; la 2 (c cap a a) tanca a, b, c.
    assert resultat["g3_cicles2_24h"].to_list() == [0.0, 0.0, 0.0, 1.0]
    assert resultat["g3_cicles3_24h"].to_list() == [0.0, 0.0, 1.0, 0.0]
    assert resultat["g3_inversa_n"][3] == 1.0


def test_el_graf_coincideix_amb_la_versio_vectoritzada_i_es_causal():
    taula = aleatories()
    complet = graf.calcula_graf(taula)
    noms = [f"g3_{n}" for n in graf.HISTORIAL]
    vectoritzada = graf.historial_parella_vectoritzat(taula)
    for c in noms:
        assert np.allclose(
            complet[c].to_numpy(), vectoritzada[c].to_numpy(), rtol=1e-6, atol=0.0, equal_nan=True
        )
    tall = T0 + timedelta(hours=30)
    tallat = graf.calcula_graf(taula.filter(pl.col("timestamp") <= tall))
    comuna = complet.join(tallat.select("id_transaccio"), on="id_transaccio").sort("id_transaccio")
    for c in tallat.columns:
        assert np.array_equal(comuna[c].to_numpy(), tallat[c].to_numpy(), equal_nan=True), c


def test_families_cobreixen_totes_les_variables_una_sola_vegada():
    columnes = matriu.columnes_variables(("1h", "6h", "24h"))
    assert len(columnes) == 50
    grups = families.comprova_particio(columnes)
    assert len(grups) == len(families.FAMILIES)
    assert families.familia("g2_desti_import_entrades_6h") == "g2_desti_import"


def test_seleccio_greedy_amb_alternativa():
    rho = {
        frozenset(("6h", "24h")): 0.85,
        frozenset(("6h", "1h")): 0.75,
        frozenset(("1h", "24h")): 0.6,
    }
    ordre = ["6h", "24h", "1h"]
    assert seleccio_greedy(ordre, rho, 0.8) == (["6h", "1h"], False)
    assert seleccio_greedy(ordre, rho, 0.7) == (["6h", "1h"], True)
    assert seleccio_greedy(ordre, rho, 0.9) == (["6h", "24h", "1h"], False)


def test_l_especificacio_no_canvia_les_finestres_en_silenci(tmp_path):
    ruta = tmp_path / "variables.yaml"
    especificacio.escriu({"grup2": {"finestres": ["1h", "6h"]}}, ruta)
    with pytest.raises(SystemExit):
        especificacio.escriu({"grup2": {"finestres": ["1h"]}}, ruta)
    especificacio.escriu({"grup2": {"finestres": ["1h"]}}, ruta, forca=True)
    assert especificacio.finestres(ruta) == ("1h",)


def test_psi_invariant_a_transformacions_monotones():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5000), rng.normal(0.3, 1.0, size=5000)
    assert fuites.psi(a, b) == pytest.approx(fuites.psi(np.exp(a), np.exp(b)))
    assert fuites.psi(a, a) == pytest.approx(0.0, abs=1e-12)


def test_comprovacio_estatica_neta_i_detecta_l_etiqueta():
    assert fuites.comprovacio_estatica(matriu.columnes_variables(("1h", "6h"))) == []
    assert fuites.patrons_al_codi('x = taula["' + 'y"]') != []
    assert fuites.comprovacio_estatica(["dia_setmana"]) != []
