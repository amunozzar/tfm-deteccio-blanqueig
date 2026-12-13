"""Missatges de consola, fitxers de registre de cada execució i barres de progrés.

Les sortides segueixen la guia d'estil: català amb accents, punt decimal, cap separador de
milers, cap barra vertical i cap línia feta amb signes d'igual.
"""

import logging
import sys
from collections.abc import Iterable
from datetime import datetime
from typing import Optional

from tqdm import tqdm

from tfm_aml.configuracio import RUTA_REGISTRES_EXECUCIO

NOM_ARREL = "tfm_aml"
# El format per defecte de tqdm fa servir la barra vertical; aquest no.
FORMAT_PROGRES = (
    "{desc}: {percentage:3.0f}% [{bar:30}] {n_fmt}/{total_fmt} ({elapsed} < {remaining})"
)


def prepara_consola() -> None:
    """Fa que la sortida estàndard escrigui en UTF-8, també quan es redirigeix a un fitxer."""
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", errors="replace")


def configura(tasca: Optional[str] = None, nivell: int = logging.INFO) -> Optional[str]:
    """Configura els missatges de consola i, si hi ha tasca, el fitxer de registre.

    Arguments:
        tasca: Nom de la tasca (per exemple «bloc0-entorn»). Si n'hi ha, els missatges també
            es desen a logs/AAAAMMDD-HHMMSS_<tasca>.log.
        nivell: Nivell mínim dels missatges.

    Retorna:
        La ruta del fitxer de registre, o None si no se n'ha creat cap.
    """
    prepara_consola()
    arrel = logging.getLogger(NOM_ARREL)
    arrel.setLevel(nivell)
    arrel.handlers.clear()
    arrel.propagate = False

    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(logging.Formatter("%(message)s"))
    arrel.addHandler(consola)

    if tasca is None:
        return None
    RUTA_REGISTRES_EXECUCIO.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d-%H%M%S")
    ruta = RUTA_REGISTRES_EXECUCIO / f"{marca}_{tasca}.log"
    fitxer = logging.FileHandler(ruta, encoding="utf-8")
    fitxer.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    arrel.addHandler(fitxer)
    return str(ruta)


def obte(nom: str) -> logging.Logger:
    """Retorna el registrador d'un mòdul del paquet."""
    if not nom.startswith(NOM_ARREL):
        nom = f"{NOM_ARREL}.{nom}"
    return logging.getLogger(nom)


def progres(elements: Iterable, descripcio: str, total: Optional[int] = None) -> tqdm:
    """Barra de progrés per a les tasques llargues, amb un format sense barres verticals."""
    return tqdm(elements, desc=descripcio, total=total, bar_format=FORMAT_PROGRES, ascii=" #")
