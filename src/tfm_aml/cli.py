"""Punt d'entrada de les tasques: «python -m tfm_aml <bloc> <tasca> [arguments]».

Sense arguments, llista les tasques disponibles. Cada tasca és una funció que rep la llista
d'arguments restants i retorna 0 si tot ha anat bé i un altre valor si no.
"""

import importlib
import sys
from typing import Optional

from tfm_aml import missatges

# bloc -> tasca -> (mòdul, funció, descripció)
TASQUES: dict[str, dict[str, tuple[str, str, str]]] = {
    "bloc0": {
        "entorn": (
            "tfm_aml.entorn",
            "comprova_entorn",
            "Comprova Python, biblioteques, dades, projecte antic, disc i GPU",
        ),
        "gpu": (
            "tfm_aml.entorn",
            "compara_cpu_gpu",
            "Compara el temps d'entrenament d'XGBoost a la CPU i a la GPU",
        ),
        "bloqueja": (
            "tfm_aml.entorn",
            "bloqueja_versions",
            "Escriu requirements-lock.txt amb les versions instal·lades",
        ),
        "registra": (
            "tfm_aml.registre",
            "registra_pendents",
            "Tanca les entrades pendents del registre (data i empremta)",
        ),
        "verifica": (
            "tfm_aml.registre",
            "verifica_registre",
            "Comprova que cap entrada tancada del registre ha canviat",
        ),
    },
}


def llista_tasques() -> str:
    """Text amb totes les tasques, una per línia."""
    linies = ["Tasques disponibles (python -m tfm_aml <bloc> <tasca>):"]
    for bloc, tasques in TASQUES.items():
        for nom, (_, _, descripcio) in tasques.items():
            linies.append(f"  {bloc} {nom}: {descripcio}")
    return "\n".join(linies)


def main(arguments: Optional[list[str]] = None) -> int:
    """Executa la tasca indicada als arguments i retorna el codi de sortida."""
    arguments = sys.argv[1:] if arguments is None else arguments
    missatges.prepara_consola()
    if len(arguments) < 2:
        print(llista_tasques())
        return 0 if not arguments else 2
    bloc, tasca, resta = arguments[0], arguments[1], arguments[2:]
    if bloc not in TASQUES or tasca not in TASQUES[bloc]:
        print(f"No existeix la tasca «{bloc} {tasca}».")
        print(llista_tasques())
        return 2
    modul, funcio, _ = TASQUES[bloc][tasca]
    missatges.configura(tasca=f"{bloc}-{tasca}")
    return int(getattr(importlib.import_module(modul), funcio)(resta) or 0)
