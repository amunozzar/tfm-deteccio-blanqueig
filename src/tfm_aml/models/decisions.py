"""Bloc 5c: regles de decisió preregistrades a D12 i D13, aplicades a les puntuacions desades.

L'AP estandarditzada d'una llavor és la mitjana dels tres plecs; el soroll d'una família és el
màxim menys el mínim de les cinc llavors. Les regles es van fixar abans d'executar les variants
(D12 i D13) i aquí només s'apliquen. La mateixa funció s'aplica a les puntuacions noves i a les
antigues, de manera que la paritat compara també les conclusions.
"""

import argparse
from pathlib import Path

import numpy as np

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

RUTA_DECISIONS = RUTA_INFORMES / "escala" / "decisions_5c.txt"


class Families:
    """AP estandarditzada per model, llavor i plec, llegida d'una carpeta de puntuacions."""

    def __init__(self, arrel: Path, clau_prova: str, ctx, plecs, pi_ref: float):
        self.arrel, self.clau = arrel, clau_prova
        self.ctx, self.plecs, self.pi_ref = ctx, plecs, pi_ref
        self.memoria: dict = {}

    def per_plec(self, model: str) -> dict[int, list[float]]:
        if model not in self.memoria:
            from tfm_aml.avaluacio.metriques import Puntuacions

            fitxers = (self.arrel / model).glob(f"{self.plecs[0].nom}_s*.npz")
            llavors = sorted(int(f.stem.split("_s")[1]) for f in fitxers)
            valors = {}
            for llavor in llavors:
                valors[llavor] = []
                for plec in self.plecs:
                    s = np.load(self.arrel / model / f"{plec.nom}_s{llavor}.npz")[self.clau]
                    p = Puntuacions(s, self.ctx.y[plec.prova])
                    valors[llavor].append(p.estadistics(pi_ref=self.pi_ref)["ap_std"])
            self.memoria[model] = valors
        return self.memoria[model]

    def familia(self, model: str, plec: int = -1) -> dict:
        """Mitjana i soroll de les llavors; plec -1 és la mitjana dels tres plecs."""
        valors = self.per_plec(model)
        if not valors:
            raise SystemExit(f"No hi ha puntuacions de {model} a {self.arrel}.")
        punts = [float(np.mean(v)) if plec < 0 else float(v[plec]) for v in valors.values()]
        return {"mitjana": float(np.mean(punts)), "soroll": max(punts) - min(punts), "punts": punts}


def canvia_nivell(a: dict, b: dict) -> tuple[bool, float, float]:
    diferencia = a["mitjana"] - b["mitjana"]
    llindar = max(a["soroll"], b["soroll"])
    return abs(diferencia) > llindar, diferencia, llindar


def regles_d12(f: Families) -> tuple[dict, list[str]]:
    resultats, linies = {}, []
    e2 = f.familia("e2")
    for variant in ("s1", "s2", "s3"):
        for base in ("e3", "e4"):
            canvi, d, llindar = canvia_nivell(f.familia(f"{base}_{variant}"), f.familia(base))
            resultats[f"D12 {variant} canvia el nivell de {base}"] = canvi
            linies.append(
                f"  {base}_{variant} contra {base}: diferència {d:+.4f}, soroll més gran "
                f"{llindar:.4f}: {'canvia el nivell' if canvi else 'no canvia el nivell'}"
            )
        e3v, e4v = f.familia(f"e3_{variant}"), f.familia(f"e4_{variant}")
        llindar = max(e2["soroll"], e3v["soroll"], e4v["soroll"])
        salt_23, salt_34 = e3v["mitjana"] - e2["mitjana"], e4v["mitjana"] - e3v["mitjana"]
        robust = salt_23 > llindar and salt_34 > llindar
        resultats[f"D12 {variant} ordre E2, E3, E4 robust"] = robust
        linies.append(
            f"  ordre amb {variant}: E3 menys E2 {salt_23:+.4f}, E4 menys E3 {salt_34:+.4f}, "
            "soroll "
            f"més gran {llindar:.4f}: {'robust' if robust else 'no robust'}"
        )
    principal, s3 = f.familia("e3", 0), f.familia("e3_s3", 0)
    linies.append(
        f"  descriptiu: rang entre llavors de l'E3 al plec F1 {principal['soroll']:.4f} a "
        f"l'escala principal i {s3['soroll']:.4f} amb S3"
    )
    return resultats, linies


def regles_d13(f: Families) -> tuple[dict, list[str]]:
    e3, e4 = f.familia("e3"), f.familia("e4")
    s4, s5, s1 = f.familia("e4_s4"), f.familia("e4_s5"), f.familia("e4_s1")
    resultats, linies = {}, []
    canvis = {}
    for nom, v in (("S4", s4), ("S5", s5)):
        canvi, d, llindar = canvia_nivell(v, e4)
        canvis[nom] = canvi
        linies.append(
            f"  regla 1 ({nom} canvia el nivell de l'E4): diferència {d:+.4f}, soroll més gran "
            f"{llindar:.4f}: {'sí' if canvi else 'no'}"
        )
    d = s4["mitjana"] - e3["mitjana"]
    llindar = max(s4["soroll"], e3["soroll"])
    parella = canvis["S4"] and d <= llindar
    linies.append(
        f"  regla 2 (el parell explica el salt de l'E3 a l'E4): e4_s4 menys E3 {d:+.4f}, soroll "
        f"més gran {llindar:.4f}: {'sí' if parella else 'no'}"
    )
    linies.append(
        f"  regla 3 (l'historial del grup 2 és necessari a l'E4): {'sí' if canvis['S5'] else 'no'}"
    )
    c4, c5, c1 = (
        e4["mitjana"] - s4["mitjana"],
        e4["mitjana"] - s5["mitjana"],
        e4["mitjana"] - s1["mitjana"],
    )
    linies.append(
        f"  descriptiu: caiguda S4 {c4:.4f}, caiguda S5 {c5:.4f}, suma {c4 + c5:.4f}, caiguda S1 "
        f"{c1:.4f} (interacció aproximada {c1 - c4 - c5:+.4f})"
    )
    resultats["D13 S4 canvia el nivell de l'E4"] = canvis["S4"]
    resultats["D13 S5 canvia el nivell de l'E4"] = canvis["S5"]
    resultats["D13 el parell explica el salt de l'E3 a l'E4"] = parella
    return resultats, linies


def families_rellevants(f: Families) -> list[str]:
    models = ["e2", "e3", "e4"] + [f"{b}_{v}" for v in ("s1", "s2", "s3") for b in ("e3", "e4")]
    models += ["e4_s4", "e4_s5"]
    linies = []
    for m in models:
        v = f.familia(m)
        punts = ", ".join(f"{x:.4f}" for x in v["punts"])
        linies.append(f"  {m}: mitjana {v['mitjana']:.4f}, soroll {v['soroll']:.4f} ({punts})")
    return linies


def aplica(f: Families) -> tuple[dict, list[str]]:
    linies = ["Famílies (AP estandarditzada mitjana dels tres plecs per llavor):"]
    linies += families_rellevants(f)
    r12, l12 = regles_d12(f)
    r13, l13 = regles_d13(f)
    linies += ["Regles de D12:", *l12, "Regles de D13:", *l13]
    return {**r12, **r13}, linies


def decisions_5c(arguments: list[str]) -> int:
    """Tasca «bloc5 decisions-5c»: aplica les regles de D12 i D13 als models nous."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc5 decisions-5c").parse_args(arguments)
    ctx, plecs, pi_ref = context_prova()
    f = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    _, linies = aplica(f)
    for linia in linies:
        registre.info(linia)
    RUTA_DECISIONS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_DECISIONS.write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {RUTA_DECISIONS}")
    return 0
