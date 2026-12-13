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


def referencies(arguments: list[str]) -> int:
    """Tasca «bloc3 referencies»: execució del protocol, informe principal i sensibilitat.

    La sensibilitat repeteix l'informe amb blocs de negatius de 6 hores i 500 rèpliques (la
    tasca b5sens del projecte antic). Els arguments es passen a l'execució (--dispositiu cpu).
    """
    from tfm_aml.avaluacio.execucio import executa_protocol
    from tfm_aml.avaluacio.informe_protocol import informe_protocol

    sensibilitat = [
        "--models",
        "xgb_mini:0",
        "ach:0",
        "random:0",
        "--referencia",
        "xgb_mini:0",
        "--hores-bloc-negatius",
        "6",
        "--repliques",
        "500",
        "--sufix",
        "_blk6",
    ]
    for tasca, propis in (
        (executa_protocol, arguments),
        (informe_protocol, []),
        (informe_protocol, sensibilitat),
    ):
        codi = tasca(propis)
        if codi:
            return codi
    return 0
