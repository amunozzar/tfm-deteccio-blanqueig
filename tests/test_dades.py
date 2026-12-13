"""Proves del Bloc 1 (ingesta, tipus de canvi, partició cronològica i tipologies)."""

import hashlib
from datetime import datetime

import polars as pl
import pytest

from tfm_aml.avaluacio import particio
from tfm_aml.dades import ingesta, tipologies, tipus_canvi

CAPCALERA = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
FILES_CSV = [
    "2022/09/01 00:05,0010,A1,020,B2,100.00,US Dollar,100.00,US Dollar,ACH,0",
    "2022/09/01 00:01,10,A1,020,B2,85.34,Euro,100.00,US Dollar,Wire,1",
    "2022/09/01 00:05,0010,C3,30,D4,5.00,US Dollar,5.00,US Dollar,Cash,1",
]


@pytest.fixture
def csv(tmp_path):
    ruta = tmp_path / "trans.csv"
    ruta.write_text(CAPCALERA + "\n" + "\n".join(FILES_CSV) + "\n", encoding="utf-8")
    return ruta


# Ingesta


def test_la_ingesta_conserva_els_zeros_i_identifica_els_comptes_amb_el_banc(csv):
    taula = ingesta.construeix(csv)
    assert taula.schema["from_bank"] == pl.Utf8
    assert taula.schema["timestamp"] == pl.Datetime("us")
    assert taula["compte_origen"].to_list() == ["10_A1", "0010_A1", "0010_C3"]


def test_l_ordre_es_per_marca_i_fila_i_l_identificador_s_assigna_despres(csv):
    taula = ingesta.construeix(csv)
    assert taula["id_transaccio"].to_list() == [0, 1, 2]
    assert taula["fila_fitxer"].to_list() == [1, 0, 2]
    assert taula["timestamp"].is_sorted()


def test_les_estadistiques_distingeixen_bancs_amb_zeros(csv):
    resum = ingesta.estadistiques(ingesta.construeix(csv))
    assert resum["files"] == 3 and resum["blanqueig"] == 2
    assert resum["bancs_com_a_text"] == 4
    assert resum["bancs_convertits_a_enter"] == 3
    assert resum["formats_pagament"] == ["ACH", "Cash", "Wire"]
    assert set(resum["nuls"].values()) == {0}


def test_la_verificacio_d_empremtes_detecta_fitxers_diferents(tmp_path, monkeypatch):
    (tmp_path / "a.csv").write_bytes(b"contingut")
    correcta = hashlib.sha256(b"contingut").hexdigest()
    monkeypatch.setattr(
        ingesta, "carrega_yaml", lambda _: {"empremtes_sha256": {"a.csv": correcta}}
    )
    ingesta.verifica_empremtes(tmp_path)
    monkeypatch.setattr(
        ingesta, "carrega_yaml", lambda _: {"empremtes_sha256": {"a.csv": "0" * 64}}
    )
    with pytest.raises(SystemExit, match="no té l'empremta"):
        ingesta.verifica_empremtes(tmp_path)
    monkeypatch.setattr(
        ingesta, "carrega_yaml", lambda _: {"empremtes_sha256": {"b.csv": correcta}}
    )
    with pytest.raises(SystemExit, match="Falta"):
        ingesta.verifica_empremtes(tmp_path)


# Partició cronològica


def test_els_talls_no_separen_un_mateix_minut():
    marques = pl.Series(
        [datetime(2022, 9, 1, 0, minut) for minut in (0, 0, 1, 1, 1, 2, 3, 3, 4, 5)]
    )
    final_entrenament, final_validacio = particio.talls_cronologics(marques)
    assert final_entrenament == datetime(2022, 9, 1, 0, 3)
    assert final_validacio == datetime(2022, 9, 1, 0, 4)
    taula = particio.afegeix_particio(
        pl.DataFrame({"timestamp": marques}), final_entrenament, final_validacio
    )
    assert taula["particio"].to_list().count("entrenament") == 6


# Tipus de canvi


def parelles_de_prova() -> pl.DataFrame:
    files = []
    for _ in range(150):
        files.append(("entrenament", "US Dollar", "Euro", 100.0, 85.0))
        files.append(("entrenament", "Euro", "Yen", 100.0, 12000.0))
    files.append(("prova", "US Dollar", "Euro", 100.0, 1.0))  # fora de l'entrenament: s'ignora
    files.append(("entrenament", "US Dollar", "US Dollar", 100.0, 100.0))  # mateixa moneda
    return pl.DataFrame(
        files,
        schema=[
            "particio",
            "payment_currency",
            "receiving_currency",
            "amount_paid",
            "amount_received",
        ],
        orient="row",
    )


def test_les_parelles_nomes_fan_servir_l_entrenament_i_monedes_diferents():
    parelles = tipus_canvi.estima_parelles(parelles_de_prova())
    assert parelles.height == 2
    assert parelles.filter(pl.col("payment_currency") == "US Dollar")["rao_mediana"].item() == 0.85


def test_els_tipus_es_propaguen_des_del_dolar():
    tipus, pitjor = tipus_canvi.propaga_tipus(
        tipus_canvi.estima_parelles(parelles_de_prova()), "US Dollar"
    )
    assert tipus["US Dollar"] == 1.0
    assert tipus["Euro"] == pytest.approx(1 / 0.85)
    assert tipus["Yen"] == pytest.approx((1 / 0.85) / 120.0)
    assert pitjor == pytest.approx(0.0)


def test_els_imports_es_converteixen_a_dolars():
    taula = pl.DataFrame(
        {
            "amount_paid": [10.0],
            "payment_currency": ["Euro"],
            "amount_received": [1200.0],
            "receiving_currency": ["Yen"],
        }
    )
    resultat = tipus_canvi.afegeix_imports_usd(taula, {"Euro": 1.2, "Yen": 0.01})
    assert resultat["import_pagat_usd"].item() == pytest.approx(12.0)
    assert resultat["import_rebut_usd"].item() == pytest.approx(12.0)


# Tipologies


def test_les_tipologies_s_assignen_per_coincidencia_exacta(tmp_path, csv):
    patrons = tmp_path / "patrons.txt"
    patrons.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out\n"
        + FILES_CSV[1]
        + "\nEND LAUNDERING ATTEMPT - FAN-OUT\n\n"
        + "BEGIN LAUNDERING ATTEMPT - CYCLE\n"
        + FILES_CSV[2]
        + "\nEND LAUNDERING ATTEMPT - CYCLE\n",
        encoding="utf-8",
    )
    transaccions = ingesta.construeix(csv)
    positius = transaccions.filter(pl.col("is_laundering") == 1)
    assignacio, resum = tipologies.assigna(positius, tipologies.llegeix_patrons(patrons))
    assert assignacio["id_transaccio"].to_list() == [0, 2]
    assert assignacio["tipologia"].to_list() == ["FAN-OUT", "CYCLE"]
    assert assignacio["info_intent"].to_list() == ["Max 2-degree Fan-Out", ""]
    assert resum["linies_sense_coincidencia"] == 0 and resum["cobertura"] == 1.0
    assert resum["intents_per_tipologia"] == {"CYCLE": 1, "FAN-OUT": 1}


def test_una_linia_fora_d_un_intent_es_un_error(tmp_path):
    patrons = tmp_path / "patrons.txt"
    patrons.write_text(FILES_CSV[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fora d'un intent"):
        tipologies.llegeix_patrons(patrons)
