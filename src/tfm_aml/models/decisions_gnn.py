"""Blocs 7b i 8b: regles de decisió de D21 (E5) i D22 (E6) i informes del protocol.

  bloc7 decisions   aplica les regles J, K i L de D21 a les puntuacions desades
  bloc7 informe     informe del protocol amb l'E2, e4_s6, l'E4b de referència i l'E5
  bloc8 decisions   aplica les regles N, O, P i Q de D22
  bloc8 informe     informe del protocol amb e4_s6, l'E4b, l'E5, l'e5b i l'E6

Criteri de D0 (R2): dues famílies de cinc llavors tenen un nivell diferent si la diferència de les
mitjanes de l'AP estandarditzada (mitjana dels tres plecs per llavor) supera el soroll més gran de
les dues (màxim menys mínim).
  Regla J. L'E5 canvia el nivell de l'E2 (el que aporta el graf sobre les variables de la mateixa
           transacció). Es reporta el sentit.
  Regla K. L'E5 canvia el nivell d'e4_s6 (els dos exclouen tot el minut de la transacció).
  Regla L. L'E5 canvia el nivell d'e4_gfp_alea, l'E4b de referència (D20), que veu de mitjana la
           meitat del mateix minut i l'E5 no; la comparació ho declara.
  Descriptiu. La configuració triada a cada plec (pes de les il·lícites i època).

D22, amb el mateix criteri:
  Regla N. L'E6 canvia el nivell de l'e5b (l'E5 amb el mateix pressupost d'èpoques): el que
           aporten les adaptacions de Multi-GNN.
  Regla O. L'E6 canvia el nivell d'e4_s6 (els dos exclouen tot el minut).
  Regla P. L'E6 canvia el nivell de l'E4b de referència (que veu una part del mateix minut).
  Regla Q. L'e5b canvia el nivell de l'E5 (el que aporten les èpoques de més).
"""

import argparse
import json

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.models.decisions import Families, canvia_nivell

registre = missatges.obte(__name__)

MODELS = ("e2", "e4_s6", "e4_gfp_alea", "e5")
RUTA_DECISIONS = RUTA_INFORMES / "escala" / "decisions_7.txt"
REGLES = (
    ("J", "e2", "l'E5 canvia el nivell de l'E2"),
    ("K", "e4_s6", "l'E5 canvia el nivell d'e4_s6"),
    ("L", "e4_gfp_alea", "l'E5 canvia el nivell de l'E4b de referència"),
)


def text(v: bool) -> str:
    return "sí" if v else "no"


def linia_familia(model: str, v: dict) -> str:
    punts = ", ".join(f"{x:.4f}" for x in v["punts"])
    return f"  {model}: mitjana {v['mitjana']:.4f}, soroll {v['soroll']:.4f} ({punts})"


def regles_d21(f) -> tuple[dict, list[str]]:
    fam = {m: f.familia(m) for m in MODELS}
    linies = ["Famílies (AP estandarditzada mitjana dels tres plecs per llavor):"]
    linies += [linia_familia(m, fam[m]) for m in MODELS]
    linies.append("Regles de D21:")
    resultats = {}
    for lletra, model, descripcio in REGLES:
        canvi, d, soroll = canvia_nivell(fam["e5"], fam[model])
        sentit = "millor" if d > 0 else "pitjor"
        linies.append(
            f"  regla {lletra} ({descripcio}): e5 menys {model} {d:+.4f}, soroll més gran "
            f"{soroll:.4f}: {text(canvi)}" + (f" ({sentit})" if canvi else "")
        )
        resultats[f"D21 regla {lletra}"] = sentit if canvi else None
    return resultats, linies


def configuracions_triades(plecs, model: str = "e5") -> list[str]:
    carpeta = RUTA_INFORMES_PROTOCOL / ETIQUETA / model
    linies = ["Configuració triada a la llavor 0:"]
    for plec in plecs:
        fitxer = carpeta / f"{plec.nom}_s0.json"
        if not fitxer.exists():
            continue
        info = json.loads(fitxer.read_text(encoding="utf-8"))
        p = info["parametres"]
        linies.append(
            f"  {plec.nom}: pes {p['pes_positius']:g}, ocult {p['ocult']}, taxa {p['taxa']:g}, "
            f"abandonament {p['abandonament']:g}, època {info['epoques']}, AP de validació "
            f"{info['ap_validacio']:.4f} (configuració {info['millor_prova']})"
        )
    return linies


MODELS_D22 = ("e4_s6", "e4_gfp_alea", "e5", "e5b", "e6")
RUTA_DECISIONS_D22 = RUTA_INFORMES / "escala" / "decisions_8.txt"
REGLES_D22 = (
    ("N", "e6", "e5b", "l'E6 canvia el nivell de l'e5b"),
    ("O", "e6", "e4_s6", "l'E6 canvia el nivell d'e4_s6"),
    ("P", "e6", "e4_gfp_alea", "l'E6 canvia el nivell de l'E4b de referència"),
    ("Q", "e5b", "e5", "l'e5b canvia el nivell de l'E5"),
)


def regles_d22(f) -> tuple[dict, list[str]]:
    fam = {m: f.familia(m) for m in MODELS_D22}
    linies = ["Famílies (AP estandarditzada mitjana dels tres plecs per llavor):"]
    linies += [linia_familia(m, fam[m]) for m in MODELS_D22]
    linies.append("Regles de D22:")
    resultats = {}
    for lletra, model, referencia, descripcio in REGLES_D22:
        canvi, d, soroll = canvia_nivell(fam[model], fam[referencia])
        sentit = "millor" if d > 0 else "pitjor"
        linies.append(
            f"  regla {lletra} ({descripcio}): {model} menys {referencia} {d:+.4f}, soroll més "
            f"gran {soroll:.4f}: {text(canvi)}" + (f" ({sentit})" if canvi else "")
        )
        resultats[f"D22 regla {lletra}"] = sentit if canvi else None
    return resultats, linies


def escriu_decisions(linies: list[str], ruta) -> None:
    for linia in linies:
        registre.info(linia)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {ruta}")


def decisions_d22(arguments: list[str]) -> int:
    """Tasca «bloc8 decisions»."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc8 decisions").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    _, linies = regles_d22(f)
    linies += configuracions_triades(plecs, "e6")
    escriu_decisions(linies, RUTA_DECISIONS_D22)
    return 0


def informe_d22(arguments: list[str]) -> int:
    """Tasca «bloc8 informe»: cinc llavors de cada model, referència e4_s6:0."""
    from tfm_aml.models.tasques import informe_protocol, llavors

    models = [m for model in MODELS_D22 for m in llavors(model)]
    return informe_protocol(
        ["--models", *models, "--referencia", "e4_s6:0", "--sufix", "_8", *arguments]
    )


def decisions(arguments: list[str]) -> int:
    """Tasca «bloc7 decisions»."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc7 decisions").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    _, linies = regles_d21(f)
    linies += configuracions_triades(plecs)
    for linia in linies:
        registre.info(linia)
    RUTA_DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_DECISIONS.write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {RUTA_DECISIONS}")
    return 0


def informe(arguments: list[str]) -> int:
    """Tasca «bloc7 informe»: cinc llavors de cada model, referència e4_s6:0."""
    from tfm_aml.models.tasques import informe_protocol, llavors

    models = [m for model in MODELS for m in llavors(model)]
    return informe_protocol(
        ["--models", *models, "--referencia", "e4_s6:0", "--sufix", "_7", *arguments]
    )
