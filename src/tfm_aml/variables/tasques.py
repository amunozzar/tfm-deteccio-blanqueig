"""Bloc 4: execució encadenada de les tasques."""

from tfm_aml.variables.comprovacions import comprova_grups
from tfm_aml.variables.finestres import finestres
from tfm_aml.variables.fuites import fuites
from tfm_aml.variables.matriu import matriu


def tot(arguments: list[str]) -> int:
    """Tasca «bloc4 tot»: comprovacions dels grups, experiment de finestres, matriu i proves de
    fuita, en aquest ordre. Els arguments es passen a les proves de fuita (--dispositiu cpu)."""
    for tasca, propis in (
        (comprova_grups, []),
        (finestres, []),
        (matriu, []),
        (fuites, arguments),
    ):
        codi = tasca(propis)
        if codi:
            return codi
    return 0
