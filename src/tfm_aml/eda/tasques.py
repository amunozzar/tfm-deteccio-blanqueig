"""Bloc 2: execució de totes les anàlisis amb una sola càrrega de la taula."""

import time

from tfm_aml.eda import (
    artefactes,
    camuflatge,
    deriva,
    etiquetes,
    figures,
    qualitat,
    regles,
    seguiment,
    temporal,
    xarxa,
)
from tfm_aml.eda.comu import carrega_taula, informa

ANALISIS = [qualitat, etiquetes, temporal, deriva, xarxa, artefactes, camuflatge, regles, seguiment]


def tot(arguments: list[str]) -> int:
    """Tasca «bloc2 tot»: una sola càrrega, les nou anàlisis i les figures."""
    inici = time.perf_counter()
    taula = carrega_taula()
    informa(f"Taula d'anàlisi: {taula.height} files i {taula.width} columnes")
    for modul in ANALISIS:
        modul.calcula(taula)
    figures.figures([])
    informa(f"Temps total del Bloc 2: {time.perf_counter() - inici:.0f} s")
    return 0
