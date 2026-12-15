"""Bloc 6: regles de decisió de D19 i D20 (E4b) i informe del protocol.

  bloc6 decisions   aplica les regles A, B i C de D19 i, si ja hi ha e4_gfp_alea, les de D20
  bloc6 informe     informe del protocol amb e4_s6, l'E4b i les seves variants

Les regles es van fixar a D19 abans d'executar i aquí només s'apliquen, amb la mateixa regla del
soroll que D12 a D14: dues famílies de cinc llavors tenen nivells diferents si la diferència de
mitjanes supera el soroll més gran (màxim menys mínim de les llavors).

  Regla A. L'E4b (e4_gfp) canvia el nivell d'e4_s6.
  Regla B. Els patrons substitueixen l'historial de la parella si l'E4b sense parella (e4_gfp_sp)
           no queda per sota d'e4_s6 més enllà del soroll.
  Regla C. L'ordre dins del minut influeix si e4_gfp_inv canvia el nivell d'e4_gfp. Si és així,
           l'AP de l'E4b es reporta com una fita superior.

D20 (Bloc 6c), amb el mateix criteri del soroll i el diagnòstic de variables.ordre_minut:
  Regla E. L'ordre del fitxer aporta informació més enllà d'un ordre aleatori si e4_gfp supera
           e4_gfp_alea més enllà del soroll.
  Regla F. L'E4b amb ordre aleatori (e4_gfp_alea) canvia el nivell d'e4_s6. Es reporta el sentit.
  Descriptiu. e4_gfp_alea contra e4_gfp_inv.
  Referència. e4_gfp_alea és l'E4b de referència per als blocs següents, sigui quin sigui el
           resultat; e4_gfp es reporta com a fita superior.
  Lectura. Fixada a D20: si la regla E és no, els dos ordres són equivalents; si és sí i la
           posició de les il·lícites està associada a l'etiqueta, e4_gfp aprofita un artefacte del
           fitxer; si és sí, la posició no hi està associada i l'ordre segueix el flux dins dels
           intents, e4_gfp és la fita d'un sistema que conegués l'ordre exacte d'arribada; en
           qualsevol altre cas, l'avantatge d'e4_gfp es tracta com un artefacte del fitxer.
"""

import argparse
import json

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.models.decisions import Families, canvia_nivell

registre = missatges.obte(__name__)

MODELS = ("e4_s6", "e4_gfp", "e4_gfp_sp", "e4_gfp_inv")
MODEL_ALEATORI = "e4_gfp_alea"
RUTA_DECISIONS = RUTA_INFORMES / "escala" / "decisions_6.txt"
RUTA_DIAGNOSTIC = RUTA_INFORMES / "escala" / "ordre_minut.json"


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


def lectura_d20(e: bool, diagnostic: dict) -> str:
    if not e:
        return (
            "l'ordre del fitxer no aporta informació més enllà d'un ordre aleatori: e4_gfp i "
            "e4_gfp_alea són equivalents"
        )
    if diagnostic["posicio"]["associada"]:
        return (
            "la posició dins del minut està associada a l'etiqueta: e4_gfp aprofita un artefacte "
            "del fitxer i no és una fita realista"
        )
    if diagnostic["flux_intents"]["veredicte"] == "segueix el flux":
        return (
            "l'ordre del fitxer segueix el flux dels diners dins dels intents: e4_gfp és la fita "
            "d'un sistema que conegués l'ordre exacte d'arribada"
        )
    return (
        "el diagnòstic no explica la informació de l'ordre del fitxer: l'avantatge d'e4_gfp es "
        "tracta com un artefacte del fitxer"
    )


def regles_d20(f, diagnostic: dict) -> tuple[dict, list[str]]:
    fam = {m: f.familia(m) for m in ("e4_s6", "e4_gfp", "e4_gfp_inv", MODEL_ALEATORI)}
    v = fam[MODEL_ALEATORI]
    punts = ", ".join(f"{x:.4f}" for x in v["punts"])
    linies = [
        f"  {MODEL_ALEATORI}: mitjana {v['mitjana']:.4f}, soroll {v['soroll']:.4f} ({punts})",
        "Regles de D20:",
    ]
    e_canvi, de, le = canvia_nivell(fam["e4_gfp"], fam[MODEL_ALEATORI])
    e = e_canvi and de > 0
    linies.append(
        f"  regla E (l'ordre del fitxer aporta informació més enllà d'un ordre aleatori): e4_gfp "
        f"menys e4_gfp_alea {de:+.4f}, soroll més gran {le:.4f}: {text(e)}"
    )
    f_canvi, df, lf = canvia_nivell(fam[MODEL_ALEATORI], fam["e4_s6"])
    sentit = "millor" if df > 0 else "pitjor"
    linies.append(
        f"  regla F (l'E4b amb ordre aleatori canvia el nivell d'e4_s6): e4_gfp_alea menys e4_s6 "
        f"{df:+.4f}, soroll més gran {lf:.4f}: {text(f_canvi)}"
        + (f" ({sentit})" if f_canvi else "")
    )
    g_canvi, dg, lg = canvia_nivell(fam[MODEL_ALEATORI], fam["e4_gfp_inv"])
    linies.append(
        f"  descriptiu (e4_gfp_alea canvia el nivell d'e4_gfp_inv): diferència {dg:+.4f}, soroll "
        f"més gran {lg:.4f}: {text(g_canvi)}"
    )
    linies.append(
        "  referència: e4_gfp_alea és l'E4b de referència per als blocs següents; e4_gfp es "
        "reporta com a fita superior"
    )
    p, fl = diagnostic["posicio"], diagnostic["flux_intents"]
    linies.append(
        f"  diagnòstic: la posició de les il·lícites "
        f"{'està' if p['associada'] else 'no està'} associada a l'etiqueta (z {p['z']:+.2f}); "
        f"ordre del flux dins dels intents: {fl['veredicte']}"
    )
    linies.append(f"  lectura de D20: {lectura_d20(e, diagnostic)}")
    resultats = {
        "D20 regla E: l'ordre del fitxer aporta informació": e,
        "D20 regla F: l'E4b aleatori canvia el nivell d'e4_s6": f_canvi,
        "D20 sentit de la regla F": sentit if f_canvi else None,
    }
    return resultats, linies


def decisions(arguments: list[str]) -> int:
    """Tasca «bloc6 decisions»."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc6 decisions").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    _, linies = regles_d19(f)
    if f.per_plec(MODEL_ALEATORI):
        if not RUTA_DIAGNOSTIC.exists():
            raise SystemExit(
                "Falta el diagnòstic de l'ordre: executa abans «bloc6 diagnostic-ordre»."
            )
        diagnostic = json.loads(RUTA_DIAGNOSTIC.read_text(encoding="utf-8"))
        linies += regles_d20(f, diagnostic)[1]
    else:
        linies.append("D20: encara no hi ha puntuacions d'e4_gfp_alea.")
    for linia in linies:
        registre.info(linia)
    RUTA_DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_DECISIONS.write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {RUTA_DECISIONS}")
    return 0


def informe(arguments: list[str]) -> int:
    """Tasca «bloc6 informe»: e4_s6, l'E4b i les variants (amb e4_gfp_alea si ja hi és), cinc
    llavors, referència e4_s6:0."""
    from tfm_aml.models.tasques import informe_protocol, llavors

    noms = list(MODELS)
    if any((RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / MODEL_ALEATORI).glob("*.npz")):
        noms.append(MODEL_ALEATORI)
    models = [m for model in noms for m in llavors(model)]
    return informe_protocol(
        ["--models", *models, "--referencia", "e4_s6:0", "--sufix", "_6", *arguments]
    )
