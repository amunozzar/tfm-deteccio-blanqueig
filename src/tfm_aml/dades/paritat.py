"""Bloc 1: paritat amb el projecte antic (ingesta, tipus de canvi i tipologies)."""

import json
from pathlib import Path

import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_CONFIGS, ruta_antic
from tfm_aml.dades.ingesta import RUTA_INFORMES_DADES, RUTA_TRANSACCIONS
from tfm_aml.dades.tipologies import RUTA_TIPOLOGIES
from tfm_aml.paritat import Resultat, compara_diccionaris, compara_taules

registre = missatges.obte(__name__)

# Nom antic de cada columna i el seu nom nou.
COLUMNES_TRANSACCIONS = {
    "tx_id": "id_transaccio",
    "file_row": "fila_fitxer",
    "ts": "timestamp",
    "from_acc": "from_account",
    "to_acc": "to_account",
    "amt_recv": "amount_received",
    "cur_recv": "receiving_currency",
    "amt_paid": "amount_paid",
    "cur_paid": "payment_currency",
    "fmt": "payment_format",
    "y": "is_laundering",
    "src": "compte_origen",
    "dst": "compte_desti",
}
COLUMNES_TIPOLOGIES = {
    "tx_id": "id_transaccio",
    "attempt_id": "id_intent",
    "typology": "tipologia",
    "attempt_info": "info_intent",
}
COLUMNES_PARELLES = {
    "cur_paid": "payment_currency",
    "cur_recv": "receiving_currency",
    "r_med": "rao_mediana",
    "r_p05": "rao_p05",
    "r_p95": "rao_p95",
    "rel_spread": "dispersio_relativa",
}
CLAUS_INGESTA = {
    "n_rows": "files",
    "n_laundering": "blanqueig",
    "prevalence": "prevalenca",
    "ts_min": "marca_minima",
    "ts_max": "marca_maxima",
    "n_distinct_minutes": "minuts_diferents",
    "n_accounts_with_bank": "comptes_amb_banc",
    "n_accounts_without_bank": "comptes_sense_banc",
    "n_banks_as_text": "bancs_com_a_text",
    "n_banks_if_cast_to_int": "bancs_convertits_a_enter",
    "n_currencies": "monedes",
    "payment_formats": "formats_pagament",
    "nulls": "nuls",
    **COLUMNES_TRANSACCIONS,
}
CLAUS_TIPOLOGIES = {
    "n_pattern_lines": "linies_patrons",
    "n_attempts": "intents",
    "lines_unmatched": "linies_sense_coincidencia",
    "lines_ambiguous": "linies_ambigues",
    "tx_in_several_attempts": "transaccions_en_diversos_intents",
    "n_laundering_tx": "transaccions_blanqueig",
    "n_covered": "transaccions_amb_tipologia",
    "n_uncovered": "transaccions_sense_tipologia",
    "coverage": "cobertura",
    "tx_by_typology": "transaccions_per_tipologia",
    "attempts_by_typology": "intents_per_tipologia",
}


def llegeix_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def llegeix_yaml(ruta: Path) -> dict:
    return yaml.safe_load(ruta.read_text(encoding="utf-8"))


def compara_transaccions(antic: Path) -> Resultat:
    nova = pl.read_parquet(RUTA_TRANSACCIONS)
    antiga = pl.read_parquet(antic / "data" / "interim" / "trans.parquet")
    return compara_taules(
        nova,
        antiga.select(list(COLUMNES_TRANSACCIONS) + ["from_bank", "to_bank"]),
        COLUMNES_TRANSACCIONS,
    )


def compara_assignacio(antic: Path) -> Resultat:
    nova = pl.read_parquet(RUTA_TIPOLOGIES)
    antiga = pl.read_parquet(antic / "data" / "interim" / "patterns.parquet")
    return compara_taules(nova, antiga, COLUMNES_TIPOLOGIES)


def compara_parelles(antic: Path) -> Resultat:
    ordre = ["payment_currency", "receiving_currency"]
    nova = pl.read_csv(RUTA_INFORMES_DADES / "parelles_monedes.csv").sort(ordre)
    antiga = pl.read_csv(antic / "reports" / "fx_pairs.csv").rename(COLUMNES_PARELLES).sort(ordre)
    return compara_taules(nova, antiga, {})


def compara_tipus(antic: Path) -> Resultat:
    nou = llegeix_yaml(RUTA_CONFIGS / "tipus_canvi.yaml")
    vell = llegeix_yaml(antic / "configs" / "fx_rates.yaml")
    talls = llegeix_yaml(antic / "configs" / "protocol.yaml")["split"]
    comparable_nou = {
        "usd_per_unitat": nou["usd_per_unitat"],
        "inconsistencia_relativa_maxima": nou["inconsistencia_relativa_maxima"],
        "final_entrenament": nou["final_entrenament"],
        "final_validacio": nou["final_validacio"],
    }
    comparable_vell = {
        "usd_per_unitat": vell["usd_per_unit"],
        "inconsistencia_relativa_maxima": vell["max_rel_inconsistency"],
        "final_entrenament": str(talls["t_train_end"]),
        "final_validacio": str(talls["t_val_end"]),
    }
    return compara_diccionaris(comparable_nou, comparable_vell, {})


def compara_informes(antic: Path) -> list[tuple[str, Resultat]]:
    ingesta = compara_diccionaris(
        llegeix_json(RUTA_INFORMES_DADES / "ingesta.json"),
        llegeix_json(antic / "reports" / "ingest_stats.json"),
        CLAUS_INGESTA,
    )
    tipologies = compara_diccionaris(
        llegeix_json(RUTA_INFORMES_DADES / "tipologies.json"),
        llegeix_json(antic / "reports" / "patterns_stats.json"),
        CLAUS_TIPOLOGIES,
    )
    return [("Informe d'ingesta", ingesta), ("Informe de tipologies", tipologies)]


def paritat(arguments: list[str]) -> int:
    """Tasca «bloc1 paritat»: compara totes les sortides del Bloc 1 amb les del projecte antic."""
    antic = ruta_antic()
    if not (antic / "data" / "interim").is_dir():
        registre.info(f"[ERROR] No es troba el projecte antic a {antic}.")
        return 1
    resultats = [
        ("Transaccions", compara_transaccions(antic)),
        ("Assignació de tipologies", compara_assignacio(antic)),
        ("Parelles de monedes", compara_parelles(antic)),
        ("Tipus de canvi i talls", compara_tipus(antic)),
        *compara_informes(antic),
    ]
    for nom, (correcte, detall) in resultats:
        registre.info(f"[{'OK' if correcte else 'ERROR'}] {nom}: {detall}")
    errors = sum(not correcte for _, (correcte, _) in resultats)
    registre.info(
        "Paritat exacta amb el projecte antic."
        if not errors
        else f"Comprovacions amb diferències: {errors}. Regla R4: cal aturar-se."
    )
    return 1 if errors else 0
