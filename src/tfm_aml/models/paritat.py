"""Bloc 5: paritat amb el Bloc 8 antic.

Bloc 5a (R1):
1. Regles: els llindars de configs/regles.yaml són els de configs/rules.yaml antic.
2. E0: puntuacions i llindars de cada plec idèntics; taula per regla idèntica.
3. E1: la mateixa C a cada plec, puntuacions i llindars amb una diferència màxima de 1e-6 (la
   regressió logística s'ajusta a la CPU amb les mateixes versions de les biblioteques).
4. Informe: resultats d'e0 (punts i intervals del bootstrap) iguals als de l'informe _b8a antic.
   Les d'e1 tenen l'excepció de D17: diferència relativa fins a 1e-4, amb el resultat com a
   [AVÍS]. Les files de xgb_mini:0 (GPU) es comparen al Bloc 3c.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.paritat import metrica_nova
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL
from tfm_aml.configuracio import ruta_antic
from tfm_aml.models import regles
from tfm_aml.models.linies_base import RUTA_REGLES_INFORME
from tfm_aml.paritat import Resultat, compara_taules

registre = missatges.obte(__name__)

TOLERANCIA_MODELS = 1e-6
# D17: les puntuacions de l'E1 depenen a l'1e-7 del nombre de fils de la biblioteca de càlcul
# numèric, i aquesta diferència mou els empats de l'informe.
ENTRADA_EXCEPCIO_E1 = "D17"
TOLERANCIA_INFORME_E1 = 1e-4
PLECS = ("F1", "F2", "F3")
VECTORS = {"va": "validacio", "te": "prova", "tail": "tram"}
COLUMNES_REGLES = {
    "amt_usd": "import_pagat_usd",
    "src_n_out_24h": "g2_origen_sortides_24h",
    "dst_n_in_24h": "g2_desti_entrades_24h",
    "src_new_cp_6h": "g2_origen_contraparts_noves_6h",
    "cross_cur": "g1_moneda_diferent",
    "fmt": "payment_format",
}
SUFIXOS = {"_5a": "_b8a"}


def condicions(especificacio: dict, antiga: bool) -> list:
    sortida = []
    for r in especificacio["rules" if antiga else "regles"]:
        if antiga:
            mode = "all" if "all" in r else "any"
            for c in r[mode]:
                sortida.append(
                    [
                        r["id"],
                        "totes" if mode == "all" else "alguna",
                        COLUMNES_REGLES[c["col"]],
                        c.get("op"),
                        c.get("q"),
                        c.get("value"),
                        c.get("in"),
                    ]
                )
        else:
            m = regles.mode(r)
            for c in r[m]:
                sortida.append(
                    [r["id"], m, c["columna"], c.get("op"), c.get("q"), c.get("valor"), c.get("en")]
                )
    return sortida


def compara_regles(antic: Path) -> Resultat:
    vella = yaml.safe_load((antic / "configs" / "rules.yaml").read_text(encoding="utf-8"))
    nova = regles.carrega()
    a, b = condicions(vella, True), condicions(nova, False)
    if a != b:
        return False, "les condicions o els llindars no coincideixen"
    return True, f"{len(nova['regles'])} regles i {len(b)} condicions amb els mateixos llindars"


def carrega_info(arrel: Path, model: str, plec: str) -> dict:
    return json.loads((arrel / model / f"{plec}_s0.json").read_text(encoding="utf-8"))


def compara_puntuacions(antic: Path, model: str, tolerancia: float) -> Resultat:
    arrel_puntuacions = antic / "data" / "processed" / "protocol" / "protocol-v1"
    arrel_informes = antic / "reports" / "protocol" / "protocol-v1"
    errors, maxima, vectors = [], 0.0, 0
    for plec in PLECS:
        vell = np.load(arrel_puntuacions / model / f"{plec}_s0.npz")
        nou = np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model / f"{plec}_s0.npz")
        for clau, nom in VECTORS.items():
            if clau not in vell.files:
                continue
            vectors += 1
            a, b = vell[clau].astype(np.float64), nou[nom].astype(np.float64)
            if a.shape != b.shape:
                errors.append(f"{plec} {nom}: mida")
                continue
            d = float(np.max(np.abs(a - b))) if len(a) else 0.0
            maxima = max(maxima, d)
            if d > tolerancia:
                errors.append(f"{plec} {nom}: diferència {d:.2e}")
        info_vella = carrega_info(arrel_informes, model, plec)
        info_nova = carrega_info(RUTA_INFORMES_PROTOCOL / ETIQUETA, model, plec)
        for k, v in info_vella["thresholds"].items():
            w = info_nova["llindars"][k]
            if (v is None) != (w is None) or (
                v is not None and abs(v - w) > tolerancia * max(1.0, abs(v))
            ):
                errors.append(f"{plec} llindar {k}")
        if model == "e1" and info_vella["C"] != info_nova["C"]:
            errors.append(f"{plec} C {info_nova['C']} (antiga {info_vella['C']})")
    if errors:
        return False, "; ".join(errors[:6])
    return True, f"{vectors} vectors i 3 jocs de llindars; diferència màxima {maxima:.1e}"


def compara_taula_regles(antic: Path) -> Resultat:
    vella = pl.read_csv(antic / "reports" / "rules" / "e0_rules.csv").with_columns(
        pl.col("part").replace({"val": "validacio", "test": "prova"})
    )
    nova = pl.read_csv(RUTA_REGLES_INFORME / "e0_regles.csv")
    return compara_taules(
        nova,
        vella,
        {
            "fold": "plec",
            "rule": "regla",
            "fires": "activacions",
            "per_day": "per_dia",
            "precision": "precisio",
        },
    )


def compara_informe(antic: Path, sufix: str, models) -> list[tuple[str, Resultat]]:
    vella = pl.read_csv(
        antic / "reports" / "protocol" / "protocol-v1" / f"results_long{SUFIXOS[sufix]}.csv"
    )
    vella = vella.with_columns(
        pl.col("metric").map_elements(metrica_nova, return_dtype=pl.String),
        pl.col("fold").replace({"MITJANA": "mitjana"}),
    ).rename(
        {"fold": "plec", "metric": "metrica", "point": "punt", "lo": "inferior", "hi": "superior"}
    )
    nova = pl.read_csv(RUTA_INFORMES_PROTOCOL / ETIQUETA / f"resultats_llargs{sufix}.csv")
    resultats = []
    claus = ["plec", "metrica"]
    for model in models:
        a = vella.filter(pl.col("model") == model).drop("model").sort(claus)
        b = nova.filter(pl.col("model") == model).drop("model").sort(claus)
        resultat = compara_taules(b, a, {}, TOLERANCIA_MODELS)
        if not resultat[0] and model.startswith("e1:"):
            amb_excepcio = compara_taules(b, a, {}, TOLERANCIA_INFORME_E1)
            if amb_excepcio[0]:
                resultat = (
                    "AVÍS",
                    f"{resultat[1]}; dins de {TOLERANCIA_INFORME_E1:g} ({ENTRADA_EXCEPCIO_E1})",
                )
        resultats.append((f"Informe {sufix}: {model}", resultat))
    return resultats


def estat(resultat) -> str:
    if resultat == "AVÍS":
        return "AVÍS"
    return "OK" if resultat else "ERROR"


def mostra(comprovacions) -> int:
    recompte = {"OK": 0, "AVÍS": 0, "ERROR": 0}
    for nom, (resultat, detall) in comprovacions:
        marca = estat(resultat)
        recompte[marca] += 1
        registre.info(f"[{marca}] {nom}: {detall}")
    registre.info(
        f"Comprovacions: {recompte['OK']} OK, {recompte['AVÍS']} avisos, "
        f"{recompte['ERROR']} errors."
    )
    if recompte["ERROR"]:
        registre.info("Regla R4: cal aturar-se i identificar la causa.")
    return 1 if recompte["ERROR"] else 0


def paritat_5a(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-5a»."""
    from tfm_aml.registre import assegura_registrada

    assegura_registrada(ENTRADA_EXCEPCIO_E1)
    antic = ruta_antic()
    comprovacions = [
        ("Regles: llindars", compara_regles(antic)),
        ("E0: puntuacions i llindars", compara_puntuacions(antic, "e0", 0.0)),
        ("E0: taula per regla", compara_taula_regles(antic)),
        ("E1: C, puntuacions i llindars", compara_puntuacions(antic, "e1", TOLERANCIA_MODELS)),
    ]
    comprovacions += compara_informe(antic, "_5a", ("e0:0", "e1:0"))
    return mostra(comprovacions)


# Diagnòstic de l'E1 (regla R4)


def puntuacions_e1(x, y, plec, codi: str, fils: Optional[int]) -> np.ndarray:
    """Puntuacions de prova de l'E1 al plec, amb el codi nou o l'antic i, opcionalment, un
    nombre fix de fils de la biblioteca de càlcul numèric."""
    import sys

    from threadpoolctl import threadpool_limits

    from tfm_aml.models import logistica

    if codi == "antic":
        sys.path.insert(0, str(ruta_antic() / "src"))
        from aml.models import logreg as modul

        def tria(*a):
            return modul.tune(*a)

        def puntua(m, xx):
            return modul.predict(m, xx)
    else:

        def tria(*a):
            return logistica.tria(*a)

        def puntua(m, xx):
            return logistica.puntua(m, xx)

    limits = threadpool_limits(limits=fils) if fils else None
    try:
        r = tria(x[plec.entrenament], y[plec.entrenament], x[plec.validacio], y[plec.validacio])
        return puntua(r["model"], x[plec.prova]).astype(np.float32).astype(np.float64)
    finally:
        if limits is not None:
            limits.restore_original_limits()


def diagnostic_e1(arguments: list[str]) -> int:
    """Tasca «bloc5 diagnostic-e1»: d'on ve la diferència de l'E1 amb el projecte antic?"""
    import argparse

    from threadpoolctl import threadpool_info

    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat
    from tfm_aml.models import logistica
    from tfm_aml.models.linies_base import carrega_columnes

    lector = argparse.ArgumentParser(prog="bloc5 diagnostic-e1")
    lector.add_argument("--plec", default="F1", choices=list(PLECS))
    opcions = lector.parse_args(arguments)
    antic = ruta_antic()
    ctx = construeix_context(amb_variables=False)
    plec = {p.nom: p for p in fes_plecs(ctx.hores, protocol_congelat())}[opcions.plec]
    x = carrega_columnes(logistica.columnes()).select(logistica.columnes()).to_numpy()
    x = x.astype(np.float32)
    for info in threadpool_info():
        registre.info(
            f"Biblioteca {info.get('internal_api')} ({info.get('version')}): "
            f"{info.get('num_threads')} fils"
        )
    desada = np.load(
        antic / "data" / "processed" / "protocol" / "protocol-v1" / "e1" / f"{plec.nom}_s0.npz"
    )
    antiga = desada["te"].astype(np.float64)
    nova_desada = np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / "e1" / f"{plec.nom}_s0.npz")
    nova_desada = nova_desada["prova"].astype(np.float64)

    def diferencia(a, b) -> str:
        return f"{float(np.max(np.abs(a - b))):.2e}"

    a = puntuacions_e1(x, ctx.y, plec, "nou", None)
    b = puntuacions_e1(x, ctx.y, plec, "nou", None)
    c = puntuacions_e1(x, ctx.y, plec, "nou", 1)
    d = puntuacions_e1(x, ctx.y, plec, "antic", None)
    e = puntuacions_e1(x, ctx.y, plec, "antic", 1)
    registre.info(f"Plec {plec.nom}, puntuacions de prova (diferència absoluta màxima):")
    registre.info(f"  A codi nou ara i desades del Bloc 5a: {diferencia(a, nova_desada)}")
    registre.info(f"  B codi nou ara, dues execucions: {diferencia(a, b)}")
    registre.info(f"  C codi nou amb 1 fil i amb els fils per defecte: {diferencia(c, a)}")
    registre.info(f"  D codi antic ara i codi nou ara: {diferencia(d, a)}")
    registre.info(f"  E codi antic amb 1 fil i codi nou amb 1 fil: {diferencia(e, c)}")
    registre.info(f"  F desades antigues i codi nou ara: {diferencia(antiga, a)}")
    registre.info(f"  G desades antigues i codi nou amb 1 fil: {diferencia(antiga, c)}")
    registre.info(f"  H desades antigues i codi antic ara: {diferencia(antiga, d)}")
    return 0
