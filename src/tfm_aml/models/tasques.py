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


def llavors(model: str, n: int = 5) -> list[str]:
    return [f"{model}:{s}" for s in range(n)]


CONJUNTS_5C = {
    "12": (["e1:0", "e2:0"], "e1:0"),
    "23": (llavors("e2") + llavors("e3"), "e2:0"),
    "34": (llavors("e3") + llavors("e4"), "e3:0"),
    "s1": (["e3:0", *llavors("e3_s1"), "e4:0", *llavors("e4_s1")], "e3:0"),
    "s2": (["e3:0", *llavors("e3_s2"), "e4:0", *llavors("e4_s2")], "e3:0"),
    "s3": (["e3:0", *llavors("e3_s3"), "e4:0", *llavors("e4_s3")], "e3:0"),
    "d": (["e3:0", "e4:0", *llavors("e4_s4"), *llavors("e4_s5")], "e4:0"),
}


CONJUNT_5D = ([*llavors("e4"), *llavors("e4_s6")], "e4:0")


def informe_5d(arguments: list[str]) -> int:
    """Tasca «bloc5 informe-5d»: l'E4 i e4_s6 amb cinc llavors (D14)."""
    models, referencia = CONJUNT_5D
    return informe_protocol(
        ["--models", *models, "--referencia", referencia, "--sufix", "_5d", *arguments]
    )


def informe_5c(arguments: list[str]) -> int:
    """Tasca «bloc5 informe-5c --conjunt X»: informes del Bloc 5c (parelles de l'escala amb cinc
    llavors i variants de D12 i D13)."""
    import argparse

    lector = argparse.ArgumentParser(prog="bloc5 informe-5c")
    lector.add_argument("--conjunt", choices=list(CONJUNTS_5C), required=True)
    opcions, resta = lector.parse_known_args(arguments)
    models, referencia = CONJUNTS_5C[opcions.conjunt]
    return informe_protocol(
        ["--models", *models, "--referencia", referencia, "--sufix", f"_5c_{opcions.conjunt}"]
        + list(resta)
    )
