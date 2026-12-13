"""Bloc 1: ingesta del CSV de transaccions d'IBM AML HI-Small.

Decisions:
1. Els bancs i els comptes es llegeixen com a text, perquè alguns tenen zeros a l'esquerra.
2. Un compte s'identifica amb el banc i el número («banc_compte»), perquè el mateix número
   pot existir en bancs diferents.
3. Les files s'ordenen per marca de temps i, en cas d'empat, per l'ordre del fitxer.
   L'identificador de transacció s'assigna després d'ordenar.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import (
    RUTA_DADES_INTERMEDIES,
    RUTA_DADES_ORIGINALS,
    RUTA_INFORMES,
    carrega_yaml,
)

registre = missatges.obte(__name__)

# Noms de les columnes del CSV d'IBM, en anglès i en minúscules (ESTIL.md).
ESQUEMA = {
    "timestamp": pl.Utf8,
    "from_bank": pl.Utf8,
    "from_account": pl.Utf8,
    "to_bank": pl.Utf8,
    "to_account": pl.Utf8,
    "amount_received": pl.Float64,
    "receiving_currency": pl.Utf8,
    "amount_paid": pl.Float64,
    "payment_currency": pl.Utf8,
    "payment_format": pl.Utf8,
    "is_laundering": pl.Int8,
}
FORMAT_MARCA = "%Y/%m/%d %H:%M"
RUTA_TRANSACCIONS = RUTA_DADES_INTERMEDIES / "transaccions.parquet"
RUTA_INFORMES_DADES = RUTA_INFORMES / "dades"


# Empremtes dels fitxers originals


def sha256_fitxer(ruta: Path, bloc: int = 1 << 20) -> str:
    """Empremta SHA-256 d'un fitxer, llegit per trossos."""
    calcul = hashlib.sha256()
    with open(ruta, "rb") as fitxer:
        for tros in iter(lambda: fitxer.read(bloc), b""):
            calcul.update(tros)
    return calcul.hexdigest()


def verifica_empremtes(carpeta: Path = RUTA_DADES_ORIGINALS) -> None:
    """Atura l'execució si algun fitxer d'IBM falta o no té l'empremta esperada."""
    for nom, esperada in carrega_yaml("dades.yaml")["empremtes_sha256"].items():
        ruta = carpeta / nom
        if not ruta.is_file():
            raise SystemExit(f"Falta {ruta}. Copia-hi les dades d'IBM (vegeu README.md).")
        if sha256_fitxer(ruta) != esperada:
            raise SystemExit(f"{nom} no té l'empremta esperada: el fitxer és diferent.")


# Lectura i ordenació


def llegeix_csv(ruta: Path) -> pl.DataFrame:
    """Llegeix el CSV d'IBM amb l'esquema fix.

    La capçalera original té dues columnes «Account»; per això s'omet i s'imposa l'esquema.
    """
    return pl.read_csv(ruta, has_header=False, skip_rows=1, schema=ESQUEMA)


def afegeix_derivades(transaccions: pl.DataFrame) -> pl.DataFrame:
    """Converteix la marca de temps i crea els identificadors dels comptes d'origen i destí."""
    return transaccions.with_columns(
        pl.col("timestamp").str.strptime(pl.Datetime("us"), FORMAT_MARCA),
        (pl.col("from_bank") + "_" + pl.col("from_account")).alias("compte_origen"),
        (pl.col("to_bank") + "_" + pl.col("to_account")).alias("compte_desti"),
    )


def construeix(ruta: Path) -> pl.DataFrame:
    """Llegeix el CSV, l'ordena de manera determinista i assigna l'identificador."""
    transaccions = llegeix_csv(ruta).with_row_index("fila_fitxer")
    return (
        afegeix_derivades(transaccions)
        .sort(["timestamp", "fila_fitxer"])
        .with_row_index("id_transaccio")
    )


# Estadístiques


def estadistiques(transaccions: pl.DataFrame) -> dict[str, Any]:
    """Resum de la taula de transaccions per a l'informe d'ingesta."""
    bancs = pl.concat([transaccions["from_bank"], transaccions["to_bank"]]).unique()
    comptes = pl.concat([transaccions["compte_origen"], transaccions["compte_desti"]])
    numeros = pl.concat([transaccions["from_account"], transaccions["to_account"]])
    monedes = pl.concat([transaccions["payment_currency"], transaccions["receiving_currency"]])
    return {
        "files": transaccions.height,
        "blanqueig": int(transaccions["is_laundering"].sum()),
        "prevalenca": float(transaccions["is_laundering"].mean()),
        "marca_minima": str(transaccions["timestamp"].min()),
        "marca_maxima": str(transaccions["timestamp"].max()),
        "minuts_diferents": transaccions["timestamp"].n_unique(),
        "comptes_amb_banc": comptes.n_unique(),
        "comptes_sense_banc": numeros.n_unique(),
        "bancs_com_a_text": bancs.n_unique(),
        "bancs_convertits_a_enter": bancs.cast(pl.Int64, strict=False).n_unique(),
        "monedes": monedes.n_unique(),
        "formats_pagament": sorted(transaccions["payment_format"].unique().to_list()),
        "nuls": {
            columna: int(transaccions[columna].null_count()) for columna in transaccions.columns
        },
    }


def desa_json(dades: dict[str, Any], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(dades, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# Tasca


def ingesta(arguments: list[str]) -> int:
    """Tasca «bloc1 ingesta»: verifica les dades, construeix la taula i en desa l'informe."""
    verifica_empremtes()
    registre.info("[OK] Empremtes dels fitxers d'IBM")
    nom = carrega_yaml("dades.yaml")["fitxer_transaccions"]
    transaccions = construeix(RUTA_DADES_ORIGINALS / nom)
    RUTA_TRANSACCIONS.parent.mkdir(parents=True, exist_ok=True)
    transaccions.write_parquet(RUTA_TRANSACCIONS)
    resum = estadistiques(transaccions)
    desa_json(resum, RUTA_INFORMES_DADES / "ingesta.json")
    registre.info(
        f"Transaccions: {resum['files']} files, {resum['blanqueig']} de blanqueig "
        f"(prevalença {resum['prevalenca']:.6f})"
    )
    registre.info(f"Període: de {resum['marca_minima']} a {resum['marca_maxima']}")
    registre.info(f"Comptes: {resum['comptes_amb_banc']}, bancs: {resum['bancs_com_a_text']}")
    registre.info(f"Escrit: {RUTA_TRANSACCIONS}")
    return 0
