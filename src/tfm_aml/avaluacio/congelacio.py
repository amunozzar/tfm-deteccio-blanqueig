"""Bloc 3b: taula descriptiva dels plecs i congelació del protocol.

La taula només fa servir recomptes de files i de positius, mai cap model: és la mateixa
informació que es va mirar al Bloc 5 antic abans de congelar (D6).
"""

import argparse
from datetime import datetime

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.context import Context, construeix_context
from tfm_aml.avaluacio.metriques import n_alertes
from tfm_aml.avaluacio.plecs import comprova, fes_plecs
from tfm_aml.avaluacio.protocol import (
    ALERTES_DIA,
    ETIQUETA,
    RUTA_INFORMES_PROTOCOL,
    RUTA_SIGNATURA,
    assegura_no_congelat,
    carrega_protocol,
    escriu_protocol,
    hora,
    signatura,
    verifica,
)

registre = missatges.obte(__name__)

PARTS = {"entrenament": "entrenament", "validacio": "validacio", "prova": "prova"}


def comprova_origen(ctx: Context, protocol: dict) -> None:
    """Les hores del context es compten des de la primera transacció, que ha de ser l'origen."""
    if ctx.inici != hora(protocol["plecs"]["origen"]):
        raise SystemExit(
            "L'origen de les dades no coincideix amb l'origen dels plecs del protocol."
        )


def fila_plec(ctx: Context, plec) -> dict:
    fila = {"plec": plec.nom}
    for part in PARTS:
        index = getattr(plec, part)
        fila[f"{part}_files"] = int(len(index))
        fila[f"{part}_positius"] = int(ctx.y[index].sum())
        fila[f"{part}_prevalenca"] = float(ctx.y[index].mean()) if len(index) else float("nan")
    fila["validacio_k240"] = int(n_alertes(plec.dies_validacio, ALERTES_DIA, len(plec.validacio)))
    fila["prova_k240"] = int(n_alertes(plec.dies_prova, ALERTES_DIA, len(plec.prova)))
    fila["prova_positius_amb_intent"] = int((ctx.y[plec.prova] * ctx.amb_intent[plec.prova]).sum())
    fila["prova_positius_ach"] = int((ctx.y[plec.prova] * ctx.ach[plec.prova]).sum())
    for i, nom in enumerate(ctx.noms_tipologies):
        fila[f"prova_tipologia_{nom}"] = int((ctx.tipologia[plec.prova] == i).sum())
    return fila


def descriu(protocol: dict) -> tuple[Context, list, list[dict], list[str]]:
    """Plecs, una fila descriptiva per plec i problemes (incloent-hi el mínim de positius)."""
    problemes = comprova(protocol)
    ctx = construeix_context(amb_variables=False)
    comprova_origen(ctx, protocol)
    plecs = fes_plecs(ctx.hores, protocol)
    files = [fila_plec(ctx, plec) for plec in plecs]
    minim = protocol["plecs"]["minim_positius"]
    for fila in files:
        for part in PARTS:
            if fila[f"{part}_positius"] < minim[part]:
                problemes.append(
                    f"{fila['plec']}: {part} amb {fila[f'{part}_positius']} positius "
                    f"(mínim {minim[part]})"
                )
    return ctx, plecs, files, problemes


def informa_plecs(protocol: dict, files: list[dict]) -> None:
    for tall, fila in zip(protocol["plecs"]["talls"], files, strict=True):
        registre.info(
            f"{tall['nom']}: entrenament fins a {tall['final_entrenament']}, validació fins a "
            f"{tall['final_validacio']}, prova fins a {tall['final_prova']}"
        )
        for part in PARTS:
            registre.info(
                f"   {part}: {fila[f'{part}_files']} files, {fila[f'{part}_positius']} positius, "
                f"prevalença {fila[f'{part}_prevalenca']:.6f}"
            )
        sostre = min(1.0, fila["prova_k240"] / fila["prova_positius"])
        registre.info(
            f"   capacitat de 240 al dia: {fila['validacio_k240']} alertes a la validació i "
            f"{fila['prova_k240']} a la prova; recall màxim a la prova {sostre:.3f}; "
            f"positius amb intent {fila['prova_positius_amb_intent']}, "
            f"ACH {fila['prova_positius_ach']}"
        )


def descriu_plecs(arguments: list[str]) -> int:
    """Tasca «bloc3 descriu-plecs»: taula descriptiva dels plecs, sense cap model."""
    protocol = carrega_protocol()
    _, _, files, problemes = descriu(protocol)
    informa_plecs(protocol, files)
    RUTA_INFORMES_PROTOCOL.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(files).write_csv(RUTA_INFORMES_PROTOCOL / "taula_plecs.csv")
    registre.info(f"Escrit: {RUTA_INFORMES_PROTOCOL / 'taula_plecs.csv'}")
    registre.info("Problemes: " + ("; ".join(problemes) if problemes else "cap"))
    return 1 if problemes else 0


def congela_protocol(arguments: list[str]) -> int:
    """Tasca «bloc3 congela-protocol»: referències, alertes per finestra, congelació i signatura."""
    lector = argparse.ArgumentParser(prog="bloc3 congela-protocol")
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    assegura_no_congelat("tornar-lo a congelar")
    protocol = carrega_protocol()
    ctx, plecs, files, problemes = descriu(protocol)
    if problemes and not opcions.forca:
        raise SystemExit("No es congela: " + "; ".join(problemes))
    prova = np.concatenate([plec.prova for plec in plecs])
    protocol["pressupost"]["alertes_per_finestra"] = {
        plec.nom: {
            "validacio": int(n_alertes(plec.dies_validacio, ALERTES_DIA, len(plec.validacio))),
            "prova": int(n_alertes(plec.dies_prova, ALERTES_DIA, len(plec.prova))),
        }
        for plec in plecs
    }
    protocol["referencia"] = {
        "pi_ref": float(ctx.y[prova].mean()),
        "pi_ref_ach": float(ctx.y[prova][ctx.ach[prova]].mean()),
        "nota": (
            "Prevalença de la unió de les tres proves; només serveix per estandarditzar l'AP (D5)"
        ),
    }
    protocol["congelat"] = True
    protocol["congelat_el"] = datetime.now().strftime("%Y-%m-%d")
    escriu_protocol(protocol)
    RUTA_SIGNATURA.write_text(signatura(protocol) + "\n", encoding="ascii")
    correcte, missatge = verifica()
    registre.info(f"[{'OK' if correcte else 'ERROR'}] Protocol {ETIQUETA} congelat: {missatge}")
    referencia = protocol["referencia"]
    registre.info(f"pi_ref {referencia['pi_ref']:.10f}, pi_ref_ach {referencia['pi_ref_ach']:.10f}")
    return 0 if correcte else 1
