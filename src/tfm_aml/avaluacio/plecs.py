"""Bloc 3b: plecs d'origen mòbil amb entrenament expansiu (D2).

Cada plec té un entrenament que comença després de l'arrencada i s'allarga plec a plec, una
validació de 40 hores i una prova de 40 hores. Les proves són consecutives, no se solapen i
acaben al tall del tram final. Els intervals són semioberts, [a, b).
"""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from tfm_aml.avaluacio.particio import FORMAT_TALL
from tfm_aml.avaluacio.protocol import hora


@dataclass
class Plec:
    nom: str
    entrenament: np.ndarray
    validacio: np.ndarray
    prova: np.ndarray
    hora_inici: float
    hora_final_entrenament: float
    hora_final_validacio: float
    hora_final_prova: float

    @property
    def dies_validacio(self) -> float:
        return (self.hora_final_validacio - self.hora_final_entrenament) / 24.0

    @property
    def dies_prova(self) -> float:
        return (self.hora_final_prova - self.hora_final_validacio) / 24.0


def fes_plecs(hores: np.ndarray, protocol: dict) -> list[Plec]:
    """Índexs dels plecs a partir de les hores de cada fila respecte de l'origen del protocol."""
    config = protocol["plecs"]
    origen = hora(config["origen"])

    def h(text: str) -> float:
        return (hora(text) - origen).total_seconds() / 3600.0

    inici = h(config["inici_entrenament"])
    plecs = []
    for tall in config["talls"]:
        a, b, c = h(tall["final_entrenament"]), h(tall["final_validacio"]), h(tall["final_prova"])
        plecs.append(
            Plec(
                tall["nom"],
                np.flatnonzero((hores >= inici) & (hores < a)),
                np.flatnonzero((hores >= a) & (hores < b)),
                np.flatnonzero((hores >= b) & (hores < c)),
                inici,
                a,
                b,
                c,
            )
        )
    return plecs


def talls_esborrany(tall_final, k: int, hores_validacio: int, hores_prova: int) -> list[dict]:
    """Proves consecutives i disjuntes que acaben al tall final, precedides per la validació."""
    talls = []
    for i in range(k):
        final_prova = tall_final - timedelta(hours=hores_prova * (k - 1 - i))
        inici_prova = final_prova - timedelta(hours=hores_prova)
        inici_validacio = inici_prova - timedelta(hours=hores_validacio)
        talls.append(
            {
                "nom": f"F{i + 1}",
                "final_entrenament": inici_validacio.strftime(FORMAT_TALL),
                "final_validacio": inici_prova.strftime(FORMAT_TALL),
                "final_prova": final_prova.strftime(FORMAT_TALL),
            }
        )
    return talls


def problemes_talls(config: dict, inici, tall_final) -> list[str]:
    problemes, anterior_prova, anterior_entrenament = [], None, None
    for tall in config["talls"]:
        a, b, c = (
            hora(tall["final_entrenament"]),
            hora(tall["final_validacio"]),
            hora(tall["final_prova"]),
        )
        nom = tall["nom"]
        if not (inici < a < b < c):
            problemes.append(f"{nom}: les dates no són creixents")
        if abs((b - a).total_seconds() / 3600.0 - config["hores_validacio"]) > 1e-6:
            problemes.append(f"{nom}: la validació no dura les hores previstes")
        if abs((c - b).total_seconds() / 3600.0 - config["hores_prova"]) > 1e-6:
            problemes.append(f"{nom}: la prova no dura les hores previstes")
        if c > tall_final:
            problemes.append(f"{nom}: la prova arriba al tram final")
        if anterior_prova is not None and b < anterior_prova:
            problemes.append(f"{nom}: la prova se solapa amb la del plec anterior")
        if anterior_entrenament is not None and a <= anterior_entrenament:
            problemes.append(f"{nom}: l'entrenament no és expansiu")
        anterior_prova, anterior_entrenament = c, a
    return problemes


def comprova(protocol: dict) -> list[str]:
    """Llista de problemes del protocol (buida si és coherent)."""
    config = protocol.get("plecs")
    if not config:
        return ["falta la secció plecs"]
    origen, inici = hora(config["origen"]), hora(config["inici_entrenament"])
    problemes = []
    if inici < origen + timedelta(hours=int(protocol["arrencada"]["hores"])):
        problemes.append("l'entrenament comença abans del final de l'arrencada")
    if len(config["talls"]) < 3:
        problemes.append("calen almenys tres plecs")
    problemes += problemes_talls(config, inici, hora(protocol["tram_final"]["tall"]))
    llindars = protocol.get("llindars", {})
    if llindars.get("ajust") != "validacio" or llindars.get("reentrena_despres") is not False:
        problemes.append(
            "el llindar s'ha de fixar a la validació i el model no es reentrena després"
        )
    if 240 not in protocol.get("pressupost", {}).get("graella", []):
        problemes.append("el pressupost principal (240) no és a la graella")
    return problemes
