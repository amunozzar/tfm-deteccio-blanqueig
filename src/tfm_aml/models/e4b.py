"""Bloc 6: regles de decisió de D19 (E4b) i informe del protocol.

  bloc6 decisions   aplica les regles A, B i C de D19 a les puntuacions desades
  bloc6 informe     informe del protocol amb e4_s6, l'E4b i les seves dues variants

Les regles es van fixar a D19 abans d'executar i aquí només s'apliquen, amb la mateixa regla del
soroll que D12 a D14: dues famílies de cinc llavors tenen nivells diferents si la diferència de
mitjanes supera el soroll més gran (màxim menys mínim de les llavors).

  Regla A. L'E4b (e4_gfp) canvia el nivell d'e4_s6.
  Regla B. Els patrons substitueixen l'historial de la parella si l'E4b sense parella (e4_gfp_sp)
           no queda per sota d'e4_s6 més enllà del soroll.
  Regla C. L'ordre dins del minut influeix si e4_gfp_inv canvia el nivell d'e4_gfp. Si és així,
           l'AP de l'E4b es reporta com una fita superior.
"""

import argparse

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.models.decisions import Families, canvia_nivell

registre = missatges.obte(__name__)

MODELS = ("e4_s6", "e4_gfp", "e4_gfp_sp", "e4_gfp_inv")
RUTA_DECISIONS = RUTA_INFORMES / "escala" / "decisions_6.txt"


def text(v: bool) -> str:
    return "sí" if v else "no"


def regles_d19(f: Families) -> tuple[dict, list[str]]:
    fam = {m: f.familia(m) for m in MODELS}
    linies = ["Famílies (AP estandarditzada mitjana dels tres plecs per llavor):"]
    for m, v in fam.items():
        punts = ", ".join(f"{x:.4f}" for x in v["punts"])
        linies.append(f"  {m}: mitjana {v['mitjana']:.4f}, soroll {v['soroll']:.4f} ({punts})")
    linies.append("Regles de D19:")
    a, da, la = canvia_nivell(fam["e4_gfp"], fam["e4_s6"])
    sentit = "millor" if da > 0 else "pitjor"
    linies.append(
        f"  regla A (l'E4b canvia el nivell d'e4_s6): diferència {da:+.4f}, soroll més gran "
        f"{la:.4f}: {text(a)}" + (f" ({sentit})" if a else "")
    )
    b_canvi, db, lb = canvia_nivell(fam["e4_gfp_sp"], fam["e4_s6"])
    substitueix = not (b_canvi and db < 0)
    linies.append(
        f"  regla B (els patrons substitueixen l'historial de la parella): e4_gfp_sp menys e4_s6 "
        f"{db:+.4f}, soroll més gran {lb:.4f}: {text(substitueix)}"
    )
    c, dc, lc = canvia_nivell(fam["e4_gfp_inv"], fam["e4_gfp"])
    linies.append(
        f"  regla C (l'ordre dins del minut influeix): e4_gfp_inv menys e4_gfp {dc:+.4f}, soroll "
        f"més gran {lc:.4f}: {text(c)}"
        + ("; l'AP de l'E4b es reporta com una fita superior" if c else "")
    )
    d_desc, dd, ld = canvia_nivell(fam["e4_gfp_sp"], fam["e4_gfp"])
    linies.append(
        f"  descriptiu (l'E4b perd nivell sense la parella): e4_gfp_sp menys e4_gfp {dd:+.4f}, "
        f"soroll més gran {ld:.4f}: {text(d_desc and dd < 0)}"
    )
    resultats = {
        "D19 regla A: l'E4b canvia el nivell d'e4_s6": a,
        "D19 regla B: els patrons substitueixen la parella": substitueix,
        "D19 regla C: l'ordre dins del minut influeix": c,
    }
    return resultats, linies


def decisions(arguments: list[str]) -> int:
    """Tasca «bloc6 decisions»."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc6 decisions").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    _, linies = regles_d19(f)
    for linia in linies:
        registre.info(linia)
    RUTA_DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_DECISIONS.write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {RUTA_DECISIONS}")
    return 0


def informe(arguments: list[str]) -> int:
    """Tasca «bloc6 informe»: e4_s6, l'E4b i les variants, cinc llavors, referència e4_s6:0."""
    from tfm_aml.models.tasques import informe_protocol, llavors

    models = [m for model in MODELS for m in llavors(model)]
    return informe_protocol(
        ["--models", *models, "--referencia", "e4_s6:0", "--sufix", "_6", *arguments]
    )
