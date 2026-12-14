"""Bloc 5: tasques compostes."""

from tfm_aml.avaluacio.informe_protocol import informe_protocol


def informe_5a(arguments: list[str]) -> int:
    """Tasca «bloc5 informe-5a»: informe del protocol amb xgb_mini:0, e0:0 i e1:0."""
    return informe_protocol(
        ["--models", "xgb_mini:0", "e0:0", "e1:0", "--referencia", "xgb_mini:0", "--sufix", "_5a"]
        + list(arguments)
    )
