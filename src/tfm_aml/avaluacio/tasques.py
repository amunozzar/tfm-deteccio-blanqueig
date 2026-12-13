"""Bloc 3: execució encadenada de les tasques."""

from tfm_aml.avaluacio.ablacio import ablacio
from tfm_aml.avaluacio.informe_ablacio import informe_ablacio
from tfm_aml.avaluacio.protocol import decisions
from tfm_aml.variables.minimes import variables_minimes


def tot(arguments: list[str]) -> int:
    """Tasca «bloc3 tot»: decisions, variables mínimes, ablació i informe, en aquest ordre.

    Els arguments es passen a l'ablació (per exemple, --dispositiu cpu).
    """
    for tasca, propis in (
        (decisions, []),
        (variables_minimes, []),
        (ablacio, arguments),
        (informe_ablacio, []),
    ):
        codi = tasca(propis)
        if codi:
            return codi
    return 0
