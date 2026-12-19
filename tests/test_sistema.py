"""Proves del sistema i del quadre de comandament de D27 (Bloc 10b)."""

import json
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from tfm_aml.plataforma import bd, injeccio, quadre
from tfm_aml.plataforma import explicacio as ex
from tfm_aml.plataforma.especificacio import SERVIT


def esquema():
    return pl.Schema(
        {
            "amount_paid": pl.Float64,
            "autobucle": pl.Boolean,
            "compte_desti": pl.String,
            "compte_origen": pl.String,
            "id_transaccio": pl.UInt32,
            "import_pagat_usd": pl.Float64,
            "import_rebut_usd": pl.Float64,
            "log_import": pl.Float64,
            "mateix_banc": pl.Boolean,
            "moneda_diferent": pl.Boolean,
            "payment_currency": pl.String,
            "payment_format": pl.String,
            "timestamp": pl.Datetime("us"),
        }
    )


def test_la_injeccio_es_la_de_d15():
    inici, final = datetime(2022, 9, 7, 8, 0), datetime(2022, 9, 9, 0, 0)
    taula, patro_de, patrons = injeccio.genera(inici, final, 1000, esquema())
    assert len(patrons) == 40
    assert taula.height == sum(p["potes"] for p in patrons) == len(patro_de)
    assert taula["id_transaccio"].to_list() == list(range(1000, 1000 + taula.height))
    assert taula.schema == esquema()
    # Mateix ordre de patrons que el sistema antic (sistema_d60.json de D15).
    primers = []
    for p in patrons:
        clau = f"{p['tipologia']} {p['format']}"
        if clau not in primers:
            primers.append(clau)
    assert primers[:3] == ["SCATTER-GATHER Wire", "CYCLE ACH", "FAN-IN ACH"]
    comptes = set(taula["compte_origen"]).union(taula["compte_desti"])
    assert all(c.startswith("INJ") for c in comptes)


def test_les_potes_de_cada_tipologia():
    assert injeccio.potes("FAN-IN", 3) == [(1, 0), (2, 0), (3, 0)]
    assert injeccio.potes("CYCLE", 3) == [(0, 1), (1, 2), (2, 0)]
    assert len(injeccio.potes("SCATTER-GATHER", 8)) == 8


def test_descripcions_llegibles():
    assert ex.descriu("g1_format", 0.0) == "format de pagament: ACH"
    assert ex.descriu("g2_origen_sortides_24h", 3.0) == "pagaments sortints de l'origen (24h): 3"
    assert ex.descriu("g3_parella_n", 0.0).startswith("transferències anteriors d'aquest origen")
    assert ex.descriu("g2_desti_recencia", float("nan")).endswith("cap d'anterior")
    assert ex.descriu("g3_parella_recencia", np.float32("nan")).endswith("cap d'anterior")
    assert ex.descriu("g2_origen_sortides_24h", np.float32("nan")).endswith("sense dada")
    assert ex.text_import(16118.03) == "16.118,03"
    assert ex.grup_de("g3_cicles2_24h") == "Grup 3"
    assert ex.grup_de("aresta:12") == "Context"


def test_les_raons_de_la_combinacio_separen_el_format():
    noms = ["g1_format", "g2_origen_sortides_24h", "g1_log_import"]
    raons = ex.raons_comb(
        noms,
        np.array([0.0, 4.0, 3.5]),
        np.array([4.0, 1.0, -0.5]),
        np.array([77]),
        np.array([3.0]),
        lambda i: f"transacció {i}",
        {"e4_s6": 1.0, "e6": 1.0},
    )
    assert raons[0]["tipus"] == "condicio" and raons[0]["element"] == "g1_format"
    assert [r["element"] for r in raons[1:]] == [
        "aresta:77",
        "g2_origen_sortides_24h",
        "g1_log_import",
    ]
    assert raons[1]["contribucio"] == pytest.approx(1.5)
    assert ex.coherent(raons)
    assert not ex.coherent([raons[0], {"tipus": "variable", "element": "g1_log_import"}])


def test_el_mapa_dels_atributs_coincideix_amb_l_amplada():
    from tfm_aml.models.logistica import columnes
    from tfm_aml.plataforma.gnn_flux import aplica_atributs

    atributs = {
        "numeriques": {
            n: {"mediana": 0.0, "mitjana": 0.0, "desviacio": 1.0}
            for n in ("g1_log_import", "g1_hora_sin", "g1_hora_cos", "g1_log_diferencia_import")
        },
        "categoriques": {"g1_format": [0, 1, 3], "g1_moneda_pagada": [0, 2]},
    }
    mapa = ex.mapa_atributs(atributs)
    amplada = aplica_atributs(np.zeros((1, len(columnes()))), columnes(), atributs).shape[1]
    assert max(c for m in mapa.values() for c in m["columnes"]) == amplada - 1
    assert list(mapa["g1_format"]["valors"]) == [0, 1, 3]


def base_de_dades(tmp_path):
    ruta = tmp_path / "prova.sqlite"
    con = bd.obre(ruta)
    bd.desa_valor(con, "fase", "directe")
    for b in (3600, 3660, 7200):
        con.execute(
            f"INSERT INTO lots VALUES ({', '.join('?' * (len(bd.ETAPES) + 6))})",
            (b, "x", 10, 10, *[0.001] * len(bd.ETAPES), 0.01, 30.0),
        )
    for i, b in enumerate((3600, 3660, 7200)):
        con.execute(
            "INSERT INTO puntuades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                i,
                b,
                "2022-09-07 01:00",
                f"A{i}",
                "B",
                100.0,
                "ACH",
                0.9,
                0.8,
                5.0,
                0.7,
                1,
                1,
                1,
                0,
                0.0,
                None,
                30.0,
            ),
        )
        con.execute(
            "INSERT INTO alertes VALUES (?,?,?,?,?,?,?,?,?)",
            (i + 1, i, b, SERVIT, 5.0, 0.7, None, 1, "FAN-IN"),
        )
        con.execute(
            "INSERT INTO raons VALUES (?,?,?,?,?,?,?)",
            (i + 1, 1, "condicio", "g1_format", "format de pagament: ACH", 0.0, 2.0),
        )
        con.execute(
            "INSERT INTO raons VALUES (?,?,?,?,?,?,?)",
            (i + 1, 2, "variable", "g3_parella_n", "parella: 0", 0.0, 0.5),
        )
    con.commit()
    return ruta, con


def test_l_estat_del_quadre_no_mostra_etiquetes_en_directe(tmp_path):
    ruta, con = base_de_dades(tmp_path)
    e = quadre.estat(bd.lectura(ruta))
    assert e["transaccions"] == 3 and e["alertes"] == 3
    assert [h["alertes"] for h in e["per_hora"]] == [2, 1]
    assert e["cua"][0]["motiu"] == "parella: 0"
    assert all(a["etiqueta"] is None for a in e["cua"])
    d = quadre.detall(bd.lectura(ruta), 1)
    assert d["etiqueta"] is None and d["raons"][0]["tipus"] == "condicio"
    bd.desa_valor(con, "fase", "acabat")
    bd.desa_valor(con, "avaluacio", json.dumps({"models": {}}))
    con.commit()
    assert quadre.detall(bd.lectura(ruta), 1)["etiqueta"] == 1
    assert quadre.estat(bd.lectura(ruta))["avaluacio"] == {"models": {}}


def test_la_copia_estatica_porta_les_dades(tmp_path):
    ruta, _ = base_de_dades(tmp_path)
    html = tmp_path / "quadre.html"
    quadre.desa_estatic(ruta, html)
    text = html.read_text(encoding="utf-8")
    assert "/*DADES*/null" not in text and '"detalls"' in text


def test_el_control_limita_la_velocitat():
    c = quadre.Control(60)
    c.aplica("velocitat", 10**6)
    c.aplica("pausa")
    assert c.estat() == {"velocitat": 3600.0, "pausa": True}
    c.aplica("continua")
    assert not c.estat()["pausa"]


def test_la_pagina_no_te_caracters_prohibits():
    from tfm_aml.plataforma.pagina import HTML

    assert chr(124) not in HTML and "=" * 4 not in HTML and "/*DADES*/null" in HTML


def test_els_costos_de_d15():
    from tfm_aml.plataforma.sistema import costos

    c = costos(encerts=8, alertes=10, positius=20, dies=2.0, raons=[10])
    assert c["r10"]["cost_dia"] == pytest.approx((10 * 12 + 2) / 2)
    assert c["r10"]["cost_relatiu"] == pytest.approx(122 / 200)
