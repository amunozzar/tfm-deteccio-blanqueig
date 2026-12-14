"""Bloc 5: tasques compostes."""

from tfm_aml.avaluacio.informe_protocol import informe_protocol


def informe_5a(arguments: list[str]) -> int:
    """Tasca «bloc5 informe-5a»: informe del protocol amb xgb_mini:0, e0:0 i e1:0."""
    return informe_protocol(
        ["--models", "xgb_mini:0", "e0:0", "e1:0", "--referencia", "xgb_mini:0", "--sufix", "_5a"]
        + list(arguments)
    )


def informe_5b(arguments: list[str]) -> int:
    """Tasca «bloc5 informe-5b»: informe del protocol amb tota l'escala, de xgb_mini a l'E4."""
    models = ["xgb_mini:0", "e0:0", "e1:0", "e2:0", "e3:0", "e4:0"]
    return informe_protocol(
        ["--models", *models, "--referencia", "xgb_mini:0", "--sufix", "_5b"] + list(arguments)
    )
