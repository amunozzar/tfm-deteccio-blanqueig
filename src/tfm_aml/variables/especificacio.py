"""Bloc 4a: especificació de variables (configs/variables.yaml).

La llegeixen l'entrenament i el servei.

El fitxer l'escriu l'experiment de finestres i el completen la construcció de la matriu i les
proves de fuita; no s'edita a mà. Si una execució nova donés una selecció de finestres diferent de
la publicada, escriu() s'atura: una especificació publicada no canvia en silenci (per canviar-la
cal --forca i una entrada nova al registre).
"""

from pathlib import Path
from typing import Any, Optional

import yaml

from tfm_aml.configuracio import RUTA_CONFIGS

RUTA_ESPECIFICACIO = RUTA_CONFIGS / "variables.yaml"


def carrega(ruta: Optional[Path] = None) -> Optional[dict[str, Any]]:
    ruta = RUTA_ESPECIFICACIO if ruta is None else ruta
    if not ruta.exists():
        return None
    return yaml.safe_load(ruta.read_text(encoding="utf-8"))


def finestres(ruta: Optional[Path] = None) -> tuple[str, ...]:
    """Finestres triades del grup 2, en l'ordre en què es van triar."""
    especificacio = carrega(ruta)
    if not especificacio or "finestres" not in especificacio.get("grup2", {}):
        raise SystemExit(
            "Falta configs/variables.yaml: executa primer l'experiment de finestres "
            "(«bloc4 finestres»)."
        )
    return tuple(especificacio["grup2"]["finestres"])


def desa(especificacio: dict[str, Any], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(especificacio, sort_keys=False, allow_unicode=True, width=100)
    ruta.write_text(text, encoding="utf-8")


def escriu(especificacio: dict[str, Any], ruta: Optional[Path] = None, forca: bool = False) -> Path:
    ruta = RUTA_ESPECIFICACIO if ruta is None else ruta
    anterior = carrega(ruta)
    if anterior is not None and not forca:
        abans = list(anterior["grup2"]["finestres"])
        ara = list(especificacio["grup2"]["finestres"])
        if abans != ara:
            raise SystemExit(
                f"{ruta.name} ja existeix amb les finestres {abans} i l'execució nova dona {ara}. "
                "No se sobreescriu: revisa-ho i, si és intencionat, fes servir --forca i "
                "registra el canvi."
            )
    desa(especificacio, ruta)
    return ruta


def afegeix_seccions(seccions: dict[str, Any], ruta: Optional[Path] = None) -> Path:
    """Afegeix o substitueix seccions sense tocar les finestres triades."""
    ruta = RUTA_ESPECIFICACIO if ruta is None else ruta
    especificacio = carrega(ruta)
    if especificacio is None:
        raise SystemExit("Falta configs/variables.yaml: executa primer «bloc4 finestres».")
    abans = list(especificacio["grup2"]["finestres"])
    especificacio.update(seccions)
    if list(especificacio["grup2"]["finestres"]) != abans:
        raise AssertionError("afegeix_seccions no pot canviar les finestres triades.")
    desa(especificacio, ruta)
    return ruta
