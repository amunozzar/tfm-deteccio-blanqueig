"""Bloc 1: lectura de HI-Small_Patterns.txt i assignació d'intent i tipologia.

L'assignació es desa en una taula a part (id_transaccio, id_intent, tipologia, info_intent).
Així cap càlcul de variables no pot llegir per error la veritat de terreny des de la taula
principal: la tipologia només serveix per avaluar.
"""

import io
import re
from pathlib import Path
from typing import Any

import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_DADES_INTERMEDIES, RUTA_DADES_ORIGINALS, carrega_yaml
from tfm_aml.dades.ingesta import (
    ESQUEMA,
    RUTA_INFORMES_DADES,
    RUTA_TRANSACCIONS,
    afegeix_derivades,
    desa_json,
)

registre = missatges.obte(__name__)

INICI = re.compile(r"^BEGIN LAUNDERING ATTEMPT\s*-\s*([^:]+?)\s*(?::\s*(.*))?$")
FINAL = "END LAUNDERING ATTEMPT"
CLAU = [
    "timestamp",
    "compte_origen",
    "compte_desti",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
]
RUTA_TIPOLOGIES = RUTA_DADES_INTERMEDIES / "tipologies.parquet"


def llegeix_blocs(ruta: Path) -> tuple[list[str], list[int], list[str], list[str]]:
    """Separa les línies de transacció i en recorda l'intent, la tipologia i la descripció."""
    linies, intents, tipologies, informacions = [], [], [], []
    intent, tipologia, informacio = -1, None, ""
    with open(ruta, encoding="utf-8") as fitxer:
        for crua in fitxer:
            linia = crua.strip()
            if not linia:
                continue
            inici = INICI.match(linia)
            if inici:
                intent += 1
                tipologia, informacio = inici.group(1).strip(), (inici.group(2) or "").strip()
                continue
            if linia.startswith(FINAL):
                tipologia = None
                continue
            if tipologia is None:
                raise ValueError(f"Línia fora d'un intent: {linia[:80]}")
            linies.append(linia)
            intents.append(intent)
            tipologies.append(tipologia)
            informacions.append(informacio)
    return linies, intents, tipologies, informacions


def llegeix_patrons(ruta: Path) -> pl.DataFrame:
    """Taula de les línies del fitxer de patrons, llegides amb el mateix esquema que el CSV."""
    linies, intents, tipologies, informacions = llegeix_blocs(ruta)
    # El mateix lector que el CSV principal garanteix imports idèntics bit a bit.
    patrons = pl.read_csv(
        io.BytesIO("\n".join(linies).encode("utf-8")), has_header=False, schema=ESQUEMA
    )
    if patrons.height != len(linies):
        raise ValueError("El nombre de línies llegides no coincideix amb el del fitxer.")
    patrons = patrons.with_columns(
        pl.Series("id_intent", intents, dtype=pl.Int32),
        pl.Series("tipologia", tipologies),
        pl.Series("info_intent", informacions),
    )
    return afegeix_derivades(patrons).with_row_index("id_linia")


def assigna(positius: pl.DataFrame, patrons: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Relaciona cada línia de patró amb la transacció positiva idèntica.

    Arguments:
        positius: Transaccions de blanqueig de la taula principal.
        patrons: Resultat de llegeix_patrons().

    Retorna:
        La taula d'assignació i un resum amb les comprovacions de qualitat.
    """
    unio = patrons.select("id_linia", "id_intent", "tipologia", "info_intent", *CLAU).join(
        positius.select("id_transaccio", *CLAU), on=CLAU, how="left", maintain_order="left"
    )
    per_linia = unio.group_by("id_linia").agg(pl.col("id_transaccio").count().alias("n"))
    trobades = unio.filter(pl.col("id_transaccio").is_not_null())
    assignacio = (
        trobades.unique(subset="id_transaccio", keep="first", maintain_order=True)
        .select("id_transaccio", "id_intent", "tipologia", "info_intent")
        .sort("id_transaccio")
    )
    return assignacio, resum_assignacio(patrons, positius, per_linia, trobades, assignacio)


def resum_assignacio(patrons, positius, per_linia, trobades, assignacio) -> dict[str, Any]:
    per_tipologia = (
        assignacio.group_by("tipologia").len().sort(["len", "tipologia"], descending=[True, False])
    )
    intents = (
        patrons.group_by("tipologia")
        .agg(pl.col("id_intent").n_unique().alias("n"))
        .sort("tipologia")
    )
    return {
        "linies_patrons": patrons.height,
        "intents": int(patrons["id_intent"].n_unique()),
        "linies_sense_coincidencia": int((per_linia["n"] == 0).sum()),
        "linies_ambigues": int((per_linia["n"] > 1).sum()),
        "transaccions_en_diversos_intents": int(trobades.height - assignacio.height),
        "transaccions_blanqueig": positius.height,
        "transaccions_amb_tipologia": assignacio.height,
        "transaccions_sense_tipologia": positius.height - assignacio.height,
        "cobertura": assignacio.height / positius.height,
        "transaccions_per_tipologia": dict(
            zip(per_tipologia["tipologia"].to_list(), per_tipologia["len"].to_list(), strict=True)
        ),
        "intents_per_tipologia": dict(
            zip(intents["tipologia"].to_list(), intents["n"].to_list(), strict=True)
        ),
    }


def tipologies(arguments: list[str]) -> int:
    """Tasca «bloc1 tipologies»: assigna intent i tipologia a les transaccions de blanqueig."""
    positius = (
        pl.scan_parquet(RUTA_TRANSACCIONS)
        .filter(pl.col("is_laundering") == 1)
        .select("id_transaccio", *CLAU)
        .collect()
    )
    nom = carrega_yaml("dades.yaml")["fitxer_tipologies"]
    assignacio, resum = assigna(positius, llegeix_patrons(RUTA_DADES_ORIGINALS / nom))
    assignacio.write_parquet(RUTA_TIPOLOGIES)
    desa_json(resum, RUTA_INFORMES_DADES / "tipologies.json")
    registre.info(
        f"Intents: {resum['intents']}, línies: {resum['linies_patrons']}, "
        f"sense coincidència: {resum['linies_sense_coincidencia']}, "
        f"ambigües: {resum['linies_ambigues']}"
    )
    registre.info(
        f"Transaccions de blanqueig amb tipologia: {resum['transaccions_amb_tipologia']} "
        f"de {resum['transaccions_blanqueig']} (cobertura {resum['cobertura']:.4f})"
    )
    registre.info(f"Escrit: {RUTA_TIPOLOGIES}")
    return 0
