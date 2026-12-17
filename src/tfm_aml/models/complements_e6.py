"""Bloc 8c (D23): ablacions de l'E6 i combinacions de l'E6 amb els models de variables.

  bloc8 ablacions     l'E6 sense cada adaptació (pas invers, ego, ports, actualització), llavor 0,
                      amb la configuració que va triar D22 a cada plec
  bloc8 combina       comb_s6_e6 (e4_s6 i E6) i comb_alea_e6 (e4_gfp_alea i E6), cinc llavors
  bloc8 decisions-8c  regles T, U, V i W de D23
  bloc8 informe-8c    informe del protocol amb els models de referència, les combinacions i les
                      ablacions

Combinació: per a cada plec i llavor, el logit de la puntuació de cada model s'estandarditza amb la
mitjana i la desviació de la seva pròpia validació, i la puntuació combinada és la mitjana dels dos.
No s'ajusta cap pes: les dues parts pesen igual. Les puntuacions de la mateixa llavor es combinen
entre elles (e4_s6:s amb e6:s), de manera que hi ha cinc llavors de cada combinació.

Criteri de D0 (R2) per a T, U i V. Ablacions (W): amb una sola llavor, una adaptació aporta si la
caiguda de l'AP estandarditzada (E6 llavor 0 menys l'ablació, mitjana dels tres plecs) supera el
soroll de la família E6 de cinc llavors, perjudica si la caiguda és menor que menys aquest soroll i
no es distingeix en cap altre cas.
"""

import argparse
import time

import numpy as np

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.models import e6

registre = missatges.obte(__name__)

ABLACIONS = ("invers", "ego", "ports", "actualitzacio")
COMBINACIONS = {"comb_s6_e6": ("e4_s6", "e6"), "comb_alea_e6": ("e4_gfp_alea", "e6")}
DECISIO = "D23"
RUTA_DECISIONS = RUTA_INFORMES / "escala" / "decisions_8c.txt"
ESPECIFICACIO_D23 = {
    "versio": 1,
    "signatura_d22": e6.signatura(),
    "ablacions": {
        "models": [f"e6_sense_{a}" for a in ABLACIONS],
        "llavor": 0,
        "configuracio": "la triada per l'E6 a la llavor 0 de cada plec (D22)",
    },
    "combinacions": {k: list(v) for k, v in COMBINACIONS.items()},
    "metode": "mitjana dels logits estandarditzats amb la mitjana i la desviació de la validació "
    "de cada model, plec i llavor; pesos iguals; mateixa llavor",
}


def signatura() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D23)


def nom_ablacio(ablacio: str) -> str:
    return f"e6_sense_{ablacio}"


# Ablacions


def variant_ablacio(ablacio: str) -> e6.Variant:
    from tfm_aml.models.gnn_multi import arquitectura_ablacio

    return e6.Variant(
        nom_ablacio(ablacio),
        arquitectura_ablacio(ablacio),
        e6.dades_e6,
        None,
        lambda plec: e6.configuracio_llavor0("e6", plec),
    )


def ablacions(arguments: list[str]) -> int:
    """Tasca «bloc8 ablacions»."""
    lector = argparse.ArgumentParser(prog="bloc8 ablacions")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    e6.e5.torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat
    from tfm_aml.models import gnn
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    disp = e6.e5.dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    inici = time.perf_counter()
    for ablacio in ABLACIONS:
        registre.info(f"Ablació {nom_ablacio(ablacio)}, llavor 0, {disp}")
        e6.executa(variant_ablacio(ablacio), ctx, plecs, 1, disp, opcions.forca)
    registre.info(f"Temps total: {time.perf_counter() - inici:.0f} s")
    return 0


# Combinacions


def logit_estandard(s: np.ndarray, validacio: np.ndarray) -> np.ndarray:
    def logit(x):
        x = np.clip(np.asarray(x, np.float64), 1e-7, 1 - 1e-7)
        return np.log(x) - np.log1p(-x)

    lv = logit(validacio)
    return (logit(s) - lv.mean()) / max(lv.std(), 1e-12)


def combina_vectors(a: dict, b: dict) -> dict:
    """Puntuacions combinades de validació, prova i tram (si tots dos el tenen)."""
    sortida = {}
    for clau in ("validacio", "prova", "tram"):
        if clau in a and clau in b:
            ta = logit_estandard(a[clau], a["validacio"])
            tb = logit_estandard(b[clau], b["validacio"])
            sortida[clau] = (ta + tb) / 2
    return sortida


def combina_model(nom: str, components: tuple, ctx, plecs) -> int:
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL, info_buida
    from tfm_aml.avaluacio.protocol import ETIQUETA
    from tfm_aml.models.linies_base import desa_plec

    arrel = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA
    fets = 0
    for llavor in range(5):
        for plec in plecs:
            fitxers = [arrel / m / f"{plec.nom}_s{llavor}.npz" for m in components]
            if not all(f.exists() for f in fitxers):
                raise SystemExit(f"Falten puntuacions per combinar: {fitxers}")
            a, b = (dict(np.load(f)) for f in fitxers)
            v = combina_vectors(a, b)
            info = info_buida()
            info.update(components=list(components), metode=ESPECIFICACIO_D23["metode"])
            info.update(signatura_d23=signatura(), dispositiu="cpu")
            desa_plec(nom, plec, v["validacio"], v["prova"], v.get("tram"), info, ctx, llavor)
            fets += 1
    return fets


def combina(arguments: list[str]) -> int:
    """Tasca «bloc8 combina»."""
    argparse.ArgumentParser(prog="bloc8 combina").parse_args(arguments)
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    for nom, components in COMBINACIONS.items():
        n = combina_model(nom, components, ctx, plecs)
        registre.info(f"{nom}: {' i '.join(components)}, {n} plecs i llavors desats")
    return 0


# Regles i informe


def text(v: bool) -> str:
    return "sí" if v else "no"


def regles_combinacions(fam: dict) -> tuple[dict, list[str]]:
    from tfm_aml.models.decisions import canvia_nivell

    regles = (
        ("T", "comb_s6_e6", "e4_s6"),
        ("U", "comb_s6_e6", "e6"),
        ("V", "comb_alea_e6", "e4_gfp_alea"),
    )
    linies, resultats = [], {}
    for lletra, model, referencia in regles:
        canvi, d, soroll = canvia_nivell(fam[model], fam[referencia])
        sentit = "millor" if d > 0 else "pitjor"
        linies.append(
            f"  regla {lletra} ({model} canvia el nivell d'{referencia}): diferència {d:+.4f}, "
            f"soroll més gran {soroll:.4f}: {text(canvi)}" + (f" ({sentit})" if canvi else "")
        )
        resultats[f"D23 regla {lletra}"] = sentit if canvi else None
    return resultats, linies


def regla_ablacions(fam_e6: dict, valors: dict) -> tuple[dict, list[str]]:
    """valors: AP estandarditzada mitjana dels plecs de cada ablació (llavor 0)."""
    base, soroll = fam_e6["punts"][0], fam_e6["soroll"]
    linies, resultats = [], {}
    for ablacio, valor in valors.items():
        caiguda = base - valor
        if caiguda > soroll:
            veredicte = "aporta"
        elif caiguda < -soroll:
            veredicte = "perjudica"
        else:
            veredicte = "no es distingeix"
        linies.append(
            f"  regla W (sense {ablacio}): {valor:.4f}, caiguda {caiguda:+.4f} respecte de l'E6 "
            f"llavor 0 ({base:.4f}), soroll de l'E6 {soroll:.4f}: l'adaptació {veredicte}"
        )
        resultats[f"D23 regla W {ablacio}"] = veredicte
    return resultats, linies


def regles_d23(f) -> tuple[dict, list[str]]:
    from tfm_aml.models.decisions_gnn import linia_familia

    models = ("e4_s6", "e4_gfp_alea", "e6", *COMBINACIONS)
    fam = {m: f.familia(m) for m in models}
    linies = ["Famílies (AP estandarditzada mitjana dels tres plecs per llavor):"]
    linies += [linia_familia(m, fam[m]) for m in models]
    linies.append("Regles de D23:")
    r1, l1 = regles_combinacions(fam)
    valors = {a: f.familia(nom_ablacio(a))["punts"][0] for a in ABLACIONS}
    r2, l2 = regla_ablacions(fam["e6"], valors)
    return {**r1, **r2}, linies + l1 + l2


def decisions(arguments: list[str]) -> int:
    """Tasca «bloc8 decisions-8c»."""
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA
    from tfm_aml.models.decisions import Families
    from tfm_aml.models.decisions_gnn import escriu_decisions
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc8 decisions-8c").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    escriu_decisions(regles_d23(f)[1], RUTA_DECISIONS)
    return 0


def informe(arguments: list[str]) -> int:
    """Tasca «bloc8 informe-8c»: cinc llavors de cada model i la llavor 0 de les ablacions."""
    from tfm_aml.models.tasques import informe_protocol, llavors

    models = [m for model in ("e4_s6", "e4_gfp_alea", "e6", *COMBINACIONS) for m in llavors(model)]
    models += [f"{nom_ablacio(a)}:0" for a in ABLACIONS]
    return informe_protocol(
        ["--models", *models, "--referencia", "e4_s6:0", "--sufix", "_8c", *arguments]
    )
