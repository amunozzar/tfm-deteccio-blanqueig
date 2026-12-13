"""Bloc 1: execució de totes les tasques del bloc en ordre."""

from tfm_aml import missatges
from tfm_aml.dades.ingesta import ingesta
from tfm_aml.dades.tipologies import tipologies
from tfm_aml.dades.tipus_canvi import tipus_canvi

registre = missatges.obte(__name__)


def tot(arguments: list[str]) -> int:
    """Tasca «bloc1 tot»: ingesta, tipus de canvi i tipologies; s'atura al primer error."""
    for nom, tasca in (
        ("ingesta", ingesta),
        ("tipus-canvi", tipus_canvi),
        ("tipologies", tipologies),
    ):
        registre.info(f"Bloc 1, {nom}")
        codi = tasca(arguments)
        if codi:
            return codi
    return 0
