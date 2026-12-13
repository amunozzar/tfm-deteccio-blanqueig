"""Rutes del projecte i lectura dels fitxers de configuració."""

import os
from pathlib import Path
from typing import Any

import yaml

ARREL = Path(__file__).resolve().parents[2]
RUTA_CONFIGS = ARREL / "configs"
RUTA_DADES = ARREL / "data"
RUTA_DADES_ORIGINALS = RUTA_DADES / "raw"
RUTA_DADES_INTERMEDIES = RUTA_DADES / "interim"
RUTA_DADES_PROCESSADES = RUTA_DADES / "processed"
RUTA_INFORMES = ARREL / "reports"
RUTA_REGISTRES_EXECUCIO = ARREL / "logs"


def carrega_yaml(nom: str) -> dict[str, Any]:
    """Llegeix un fitxer YAML de la carpeta configs.

    Arguments:
        nom: Nom del fitxer, amb l'extensió (per exemple «entorn.yaml»).

    Retorna:
        El contingut del fitxer com a diccionari.
    """
    with open(RUTA_CONFIGS / nom, encoding="utf-8") as fitxer:
        return yaml.safe_load(fitxer) or {}


def ruta_antic() -> Path:
    """Carpeta del projecte antic, que només es llegeix per comprovar la paritat.

    La variable d'entorn TFM_RUTA_ANTIC té prioritat sobre el valor de configs/entorn.yaml.
    """
    valor = os.environ.get("TFM_RUTA_ANTIC") or carrega_yaml("entorn.yaml")["ruta_antic"]
    return Path(valor)
