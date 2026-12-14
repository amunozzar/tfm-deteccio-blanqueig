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
# D18: l'estudi d'e4_s2 a la GPU tria uns altres hiperparàmetres que l'estudi antic a la CPU; el
# codi reprodueix exactament els estudis antics a la CPU i, amb els hiperparàmetres antics, passa la
# regla R2. Per a aquest model, una regla R2 fallida dona AVÍS si la diferència no passa de dues
# vegades el soroll.
ENTRADA_EXCEPCIO_ESTUDI = "D18"
MODELS_EXCEPCIO_ESTUDI = ("e4_s2",)
FACTOR_EXCEPCIO_ESTUDI = 2.0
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


# Bloc 5b: escala E2, E3 i E4 (regles R2 i R3 de D0)


def ap_std_per_llavor(arrel: Path, model: str, clau_prova: str, ctx, plecs, pi_ref) -> dict:
    """AP estandarditzada mitjana entre plecs de cada llavor disponible, calculada amb les
    puntuacions desades (sense bootstrap)."""
    from tfm_aml.avaluacio.metriques import Puntuacions

    llavors = sorted(
        int(f.stem.split("_s")[1]) for f in (arrel / model).glob(f"{plecs[0].nom}_s*.npz")
    )
    resultat = {}
    for llavor in llavors:
        valors = []
        for plec in plecs:
            s = np.load(arrel / model / f"{plec.nom}_s{llavor}.npz")[clau_prova]
            p = Puntuacions(s, ctx.y[plec.prova])
            valors.append(p.estadistics(pi_ref=pi_ref)["ap_std"])
        resultat[llavor] = float(np.mean(valors))
    return resultat


def regla_r2(nous: dict, vells: dict) -> tuple[bool, str]:
    soroll_nou = max(nous.values()) - min(nous.values()) if nous else 0.0
    soroll_vell = max(vells.values()) - min(vells.values()) if vells else 0.0
    if not nous or not vells:
        return False, "falten llavors"
    diferencia = float(np.mean(list(nous.values())) - np.mean(list(vells.values())))
    soroll = max(soroll_nou, soroll_vell)
    detall = (
        f"AP estandarditzada nova {np.mean(list(nous.values())):.4f} ({len(nous)} llavors), "
        f"antiga {np.mean(list(vells.values())):.4f} ({len(vells)} llavors), diferència "
        f"{diferencia:+.4f}, soroll {soroll:.4f} (nou {soroll_nou:.4f}, antic {soroll_vell:.4f})"
    )
    return abs(diferencia) <= soroll, detall


def regla_r2_estudi(model: str, nous: dict, vells: dict):
    """Regla R2 amb l'excepció de D18 per als models que hi consten."""
    resultat = regla_r2(nous, vells)
    if resultat[0] or model not in MODELS_EXCEPCIO_ESTUDI or not nous or not vells:
        return resultat
    soroll = max(max(d.values()) - min(d.values()) for d in (nous, vells))
    diferencia = abs(float(np.mean(list(nous.values())) - np.mean(list(vells.values()))))
    if diferencia <= FACTOR_EXCEPCIO_ESTUDI * soroll:
        return (
            "AVÍS",
            f"{resultat[1]}; dins de {FACTOR_EXCEPCIO_ESTUDI:g} vegades el soroll "
            f"({ENTRADA_EXCEPCIO_ESTUDI}: estudi a la GPU diferent, codi idèntic a la CPU)",
        )
    return resultat


def context_prova():
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat

    protocol = protocol_congelat()
    ctx = construeix_context(amb_variables=False)
    return ctx, fes_plecs(ctx.hores, protocol), float(protocol["referencia"]["pi_ref"])


def compara_estudis(antic: Path, model: str) -> Resultat:
    """Estudis nous: 40 proves per plec, primera prova = partida, i nombre d'arbres en rang."""
    from tfm_aml.models.escala import RUTA_PROVES

    detalls = []
    for plec in PLECS:
        nou = pl.read_csv(RUTA_PROVES / ETIQUETA / model / f"{plec}_proves.csv")
        vell = pl.read_csv(
            antic / "reports" / "ladder" / "protocol-v1" / model / f"{plec}_trials.csv"
        )
        if nou.height != vell.height:
            return False, f"{plec}: {nou.height} proves (antic {vell.height})"
        completes = int((nou["estat"] == "COMPLETE").sum())
        detalls.append(
            f"{plec} {completes} completes (antic {int((vell['state'] == 'COMPLETE').sum())})"
        )
    return True, "; ".join(detalls)


def paritat_5b(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-5b»: regla R2 de D0 per a e2, e3 i e4."""
    import argparse

    lector = argparse.ArgumentParser(prog="bloc5 paritat-5b")
    lector.add_argument("--models", nargs="+", default=["e2", "e3", "e4"])
    opcions = lector.parse_args(arguments)
    antic = ruta_antic()
    ctx, plecs, pi_ref = context_prova()
    arrel_antiga = antic / "data" / "processed" / "protocol" / "protocol-v1"
    arrel_nova = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA
    comprovacions = []
    for model in opcions.models:
        comprovacions.append((f"{model}: estudis d'Optuna", compara_estudis(antic, model)))
        nous = ap_std_per_llavor(arrel_nova, model, "prova", ctx, plecs, pi_ref)
        vells = ap_std_per_llavor(arrel_antiga, model, "te", ctx, plecs, pi_ref)
        comprovacions.append((f"{model}: regla R2", regla_r2(nous, vells)))
    return mostra(comprovacions)


def models_diagnostic() -> list[str]:
    from tfm_aml.models import gbdt, variants

    noms = list(gbdt.MODELS)
    for decisio in variants.DECISIONS.values():
        for v in decisio["variants"]:
            noms += [f"{base}_{v}" for base in decisio["models"]]
    return noms


def resol_model(nom: str) -> tuple[list[str], dict]:
    """Columnes i descripció de variant (buida per als models de l'escala) d'un nom de model."""
    from tfm_aml.models import gbdt, variants

    if nom in gbdt.MODELS:
        return gbdt.columnes(nom), {}
    base, variant = nom.split("_", 1)
    return variants.columnes(base, variant), variants.descripcio(base, variant)


def diagnostic_escala(arguments: list[str]) -> int:
    """Tasca «bloc5 diagnostic-escala».

    --mode estudi-cpu: torna a fer l'estudi d'Optuna d'un plec a la CPU i el compara prova a prova
    amb l'antic (el codi nou ha de reproduir-lo exactament). No desa cap resultat del protocol.
    --mode parametres-antics: regla R3 de D0. Entrena el model nou (GPU) als tres plecs i a les
    llavors indicades amb els hiperparàmetres antics de cada plec i hi aplica la regla R2.
    Admet els models de l'escala (e2, e3, e4) i les variants de D12 a D14 (per exemple e4_s2):
    cada variant fa servir les seves variables, el seu espai de cerca, les seves rondes de parada i
    la seva ponderació.
    """
    import argparse

    from tfm_aml.models import gbdt
    from tfm_aml.models.escala import carrega_matriu

    lector = argparse.ArgumentParser(prog="bloc5 diagnostic-escala")
    lector.add_argument("--model", choices=models_diagnostic(), required=True)
    lector.add_argument("--mode", choices=["estudi-cpu", "parametres-antics"], required=True)
    lector.add_argument("--plec", default="F1", choices=list(PLECS))
    lector.add_argument("--llavors", type=int, default=5)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    antic = ruta_antic()
    ctx, plecs, pi_ref = context_prova()
    columnes, variant = resol_model(opcions.model)
    x = carrega_matriu(columnes, ctx)
    informes_antics = antic / "reports" / "protocol" / "protocol-v1" / opcions.model
    if opcions.mode == "estudi-cpu":
        if variant.get("mode", "ajust") != "ajust":
            raise SystemExit(
                f"{opcions.model} no fa cap estudi: reajusta amb els paràmetres del model "
                "principal."
            )
        plec = {p.nom: p for p in plecs}[opcions.plec]
        r = gbdt.ajusta(
            x[plec.entrenament],
            ctx.y[plec.entrenament],
            x[plec.validacio],
            ctx.y[plec.validacio],
            dispositiu="cpu",
            avis=registre.info,
            espai=variant.get("espai"),
            rondes_parada=variant.get("rondes_parada"),
            scale_pos_weight=variant.get("scale_pos_weight"),
        )
        vell = pl.read_csv(
            antic / "reports" / "ladder" / "protocol-v1" / opcions.model / f"{plec.nom}_trials.csv"
        )
        nou = pl.DataFrame(r["files_proves"]).rename(
            {
                "prova": "trial",
                "estat": "state",
                "ap_validacio": "ap_val",
                "darrer_aucpr": "last_aucpr",
                "arbres": "n_trees",
            }
        )
        columnes = [c for c in vell.columns if c != "fit_s"]
        resultat = compara_taules(nou.select(columnes), vell.select(columnes), {}, 1e-9)
        info = json.loads((informes_antics / f"{plec.nom}_s0.json").read_text(encoding="utf-8"))
        iguals = r["parametres"] == info["params"] and r["arbres"] == info["n_trees"]
        comprovacions = [
            (f"{opcions.model} {plec.nom}: proves a la CPU", resultat),
            (
                f"{opcions.model} {plec.nom}: model triat",
                (
                    iguals,
                    f"{r['arbres']} arbres (antic {info['n_trees']}), millor prova "
                    f"{r['millor_prova']}",
                ),
            ),
        ]
        return mostra(comprovacions)
    nous = {}
    for llavor in range(opcions.llavors):
        valors = []
        for plec in plecs:
            fitxer = informes_antics / f"{plec.nom}_s0.json"
            parametres = json.loads(fitxer.read_text(encoding="utf-8"))["params"]
            r = gbdt.reajusta(
                x[plec.entrenament],
                ctx.y[plec.entrenament],
                x[plec.validacio],
                ctx.y[plec.validacio],
                parametres,
                llavor,
                dispositiu=opcions.dispositiu,
                rondes_parada=variant.get("rondes_parada"),
                scale_pos_weight=variant.get("scale_pos_weight"),
            )
            from tfm_aml.avaluacio.metriques import Puntuacions

            s = gbdt.puntua(r["model"], x[plec.prova], r["arbres"])
            valors.append(Puntuacions(s, ctx.y[plec.prova]).estadistics(pi_ref=pi_ref)["ap_std"])
            registre.info(f"  {plec.nom} llavor {llavor}: {r['arbres']} arbres")
        nous[llavor] = float(np.mean(valors))
    arrel_antiga = antic / "data" / "processed" / "protocol" / "protocol-v1"
    vells = ap_std_per_llavor(arrel_antiga, opcions.model, "te", ctx, plecs, pi_ref)
    return mostra(
        [(f"{opcions.model}: regla R2 amb els hiperparàmetres antics", regla_r2(nous, vells))]
    )


# Bloc 5c: variants de D12 i D13


MODELS_5C = ("e3_s1", "e4_s1", "e3_s2", "e4_s2", "e3_s3", "e4_s3", "e4_s4", "e4_s5")


def paritat_5c(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-5c»: regla R2 per a les variants i comparació de les conclusions de
    D12 i D13 calculades amb les puntuacions noves i amb les antigues."""
    import argparse

    from tfm_aml.models.decisions import Families, aplica

    lector = argparse.ArgumentParser(prog="bloc5 paritat-5c")
    lector.add_argument("--models", nargs="+", default=list(MODELS_5C))
    opcions = lector.parse_args(arguments)
    antic = ruta_antic()
    ctx, plecs, pi_ref = context_prova()
    arrel_antiga = antic / "data" / "processed" / "protocol" / "protocol-v1"
    nova = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    vella = Families(arrel_antiga, "te", ctx, plecs, pi_ref)
    comprovacions = []
    for model in opcions.models:
        nous = dict(enumerate(nova.familia(model)["punts"]))
        vells = dict(enumerate(vella.familia(model)["punts"]))
        comprovacions.append((f"{model}: regla R2", regla_r2_estudi(model, nous, vells)))
    if set(opcions.models) == set(MODELS_5C):
        conclusions_noves, _ = aplica(nova)
        conclusions_velles, _ = aplica(vella)
        for nom, valor in conclusions_noves.items():
            antiga = conclusions_velles[nom]
            marca = True if valor == antiga else "AVÍS"
            comprovacions.append(
                (
                    f"Conclusió: {nom}",
                    (marca, f"nova {'sí' if valor else 'no'}, antiga {'sí' if antiga else 'no'}"),
                )
            )
    return mostra(comprovacions)


CORRESPONDENCIA_CALIBRATGE = {
    "seed": "llavor",
    "fold": "plec",
    "kind": "classe",
    "mean_p": "p_mitjana",
    "prevalence": "prevalenca",
    "ratio": "quocient",
    "pos": "positius",
}


def taula_calibratge_antiga(antic: Path) -> pl.DataFrame:
    ruta = antic / "reports" / "calibration" / "protocol-v1" / "calib_long.csv"
    if not ruta.exists():
        raise SystemExit(f"No hi ha {ruta}.")
    return pl.read_csv(ruta).rename(CORRESPONDENCIA_CALIBRATGE)


def r2_brier(nova: pl.DataFrame, vella: pl.DataFrame, model: str) -> tuple[bool, str]:
    """Regla R2 sobre el Brier calibrat (mitjana dels tres plecs per llavor)."""

    def per_llavor(t):
        t = t.filter((pl.col("model") == model) & (pl.col("classe") == "calibrada"))
        return {
            int(s): float(t.filter(pl.col("llavor") == s)["brier"].mean())
            for s in sorted(t["llavor"].unique().to_list())
        }

    nous, vells = per_llavor(nova), per_llavor(vella)
    if not nous or not vells:
        return False, "falten llavors"
    soroll = max(max(d.values()) - min(d.values()) for d in (nous, vells))
    diferencia = float(np.mean(list(nous.values())) - np.mean(list(vells.values())))
    detall = (
        f"Brier calibrat nou {np.mean(list(nous.values())):.7f}, antic "
        f"{np.mean(list(vells.values())):.7f}, diferència {diferencia:+.7f}, soroll {soroll:.7f}"
    )
    return abs(diferencia) <= soroll, detall


def paritat_5d(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-5d»: regla R2 d'e4_s6, codi del calibratge aplicat a les puntuacions
    antigues (ha de donar exactament la taula antiga), regla R2 del Brier calibrat, conclusions de
    D14 i paritat del calibratge amb el motor de servei."""
    import argparse

    from tfm_aml.models import calibratge
    from tfm_aml.models.decisions import Families
    from tfm_aml.paritat import compara_taules

    argparse.ArgumentParser(prog="bloc5 paritat-5d").parse_args(arguments)
    antic = ruta_antic()
    ctx, plecs, pi_ref = context_prova()
    arrel_antiga = antic / "data" / "processed" / "protocol" / "protocol-v1"
    comprovacions = []
    nova = Families(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA, "prova", ctx, plecs, pi_ref)
    vella = Families(arrel_antiga, "te", ctx, plecs, pi_ref)
    nous = dict(enumerate(nova.familia("e4_s6")["punts"]))
    vells = dict(enumerate(vella.familia("e4_s6")["punts"]))
    comprovacions.append(("e4_s6: regla R2", regla_r2(nous, vells)))

    antiga = taula_calibratge_antiga(antic)
    refeta, _ = calibratge.calibra_tot(arrel_antiga, ("va", "te"), ctx, plecs, pi_ref)
    comprovacions.append(
        (
            "Calibratge: codi nou amb les puntuacions antigues contra calib_long.csv",
            compara_taules(refeta, antiga, {}),
        )
    )
    ruta_nova = calibratge.RUTA_CALIBRATGE / ETIQUETA / "calibratge_llarg.csv"
    if not ruta_nova.exists():
        raise SystemExit(f"No hi ha {ruta_nova}: executa abans «bloc5 calibra».")
    taula_nova = pl.read_csv(ruta_nova)
    for model in calibratge.MODELS:
        comprovacions.append(
            (f"{model}: regla R2 del Brier calibrat", r2_brier(taula_nova, antiga, model))
        )

    noves, _ = calibratge.regles_d14(taula_nova)
    velles, _ = calibratge.regles_d14(antiga)

    def text(v):
        return v if isinstance(v, str) else ("sí" if v else "no")

    for nom, valor in noves.items():
        marca = True if valor == velles[nom] else "AVÍS"
        comprovacions.append(
            (f"Conclusió: {nom}", (marca, f"nova {text(valor)}, antiga {text(velles[nom])}"))
        )

    ruta = calibratge.RUTA_CALIBRATGE / "paritat.json"
    if ruta.exists():
        dades = json.loads(ruta.read_text(encoding="utf-8"))
        correctes = [
            bool(r["correcta"]) and r["puntuacions"] is not None for r in dades["resultats"]
        ]
        deltas = [r["delta_s"] for r in dades["resultats"]]
        diferencies = [
            r["puntuacions"]["diferencia_maxima"] for r in dades["resultats"] if r["puntuacions"]
        ]
        resultat = (
            all(correctes) and len(correctes) > 0,
            f"delta {deltas}, diferència màxima de probabilitat "
            f"{max(diferencies, default=0.0):.2e}",
        )
    else:
        resultat = (
            False,
            "falta reports/calibratge/paritat.json: executa «bloc5 paritat-calibratge»",
        )
    comprovacions.append(("Calibratge al motor de servei", resultat))
    return mostra(comprovacions)


# Bloc 5e: explicabilitat

CORRESPONDENCIA_EXPLICABILITAT = {
    "fold": "plec",
    "subset": "subconjunt",
    "feature": "variable",
    "family": "familia",
    "mean_abs": "mitjana_abs",
    "mean": "mitjana",
    "share": "quota",
    "example": "exemple",
    "row": "fila",
    "label": "etiqueta",
    "score": "puntuacio",
    "prob": "probabilitat",
    "top": "principals",
    "rest": "resta",
}
FAMILIES_ANTIGUES = {"G1 transaccio": "G1 transacció"}


def taula_explicabilitat_antiga(antic: Path, nom: str) -> pl.DataFrame:
    from tfm_aml.variables.paritat import nom_nou

    ruta = antic / "reports" / "explain" / ETIQUETA / nom
    if not ruta.exists():
        raise SystemExit(f"No hi ha {ruta}.")
    t = pl.read_csv(ruta).rename(
        {k: v for k, v in CORRESPONDENCIA_EXPLICABILITAT.items()}, strict=False
    )
    if "familia" in t.columns:
        t = t.with_columns(pl.col("familia").replace(FAMILIES_ANTIGUES))
    if "variable" in t.columns:
        t = t.with_columns(pl.col("variable").map_elements(nom_nou, return_dtype=pl.String))
    if "principals" in t.columns:
        t = t.with_columns(
            pl.col("principals").map_elements(
                lambda s: json.dumps([[nom_nou(c), v, p] for c, v, p in json.loads(s)]),
                return_dtype=pl.String,
            )
        )
    return t


def compara_principals(nova: pl.DataFrame, vella: pl.DataFrame) -> Resultat:
    """Variables, valors i contribucions principals de cada exemple."""
    if nova.height != vella.height:
        return False, f"{nova.height} exemples i l'antic en té {vella.height}"
    pitjor = 0.0
    for a, b in zip(nova["principals"].to_list(), vella["principals"].to_list(), strict=True):
        pa, pb = json.loads(a), json.loads(b)
        if [p[0] for p in pa] != [p[0] for p in pb]:
            return (
                False,
                f"variables principals diferents: {[p[0] for p in pa]} i {[p[0] for p in pb]}",
            )
        for (_, va, ca), (_, vb, cb) in zip(pa, pb, strict=True):
            for u, w in ((va, vb), (ca, cb)):
                pitjor = max(pitjor, abs(u - w) / max(abs(w), 1e-12))
    return pitjor <= TOLERANCIA_MODELS, f"diferència relativa màxima {pitjor:.2e}"


def conclusions_explicabilitat(nova_imp, nova_fam, vella_imp, vella_fam) -> list:
    """Ordre de les famílies per subconjunt i variable amb més pes de cada model (mitjana dels
    plecs)."""
    from tfm_aml.models import explicabilitat as ex

    def mitjanes(t, model, subconjunt, clau, per):
        files = t.filter((pl.col("model") == model) & (pl.col("subconjunt") == subconjunt))
        return dict(files.group_by(per).agg(pl.col(clau).mean()).select(per, clau).iter_rows())

    sortida = []
    for model in ex.MODELS:
        for s in ex.SUBCONJUNTS:
            qn = mitjanes(nova_fam, model, s, "quota", "familia")
            qv = mitjanes(vella_fam, model, s, "quota", "familia")
            on = sorted(qn, key=lambda f: -qn[f])
            ov = sorted(qv, key=lambda f: -qv[f])
            maxim = max(abs(qn[f] - qv.get(f, 0.0)) for f in qn)
            text = (
                f"nova {', '.join(on)}; antiga {', '.join(ov)}; "
                f"diferència màxima de quota {maxim:.3f}"
            )
            sortida.append(
                (
                    f"Conclusió: ordre de les famílies, {model}, {s}",
                    (True if on == ov else "AVÍS", text),
                )
            )
        gn = mitjanes(nova_imp, model, "mostra", "mitjana_abs", "variable")
        gv = mitjanes(vella_imp, model, "mostra", "mitjana_abs", "variable")
        an, av = max(gn, key=gn.get), max(gv, key=gv.get)
        deu = len(
            set(sorted(gn, key=lambda c: -gn[c])[:10]) & set(sorted(gv, key=lambda c: -gv[c])[:10])
        )
        sortida.append(
            (
                f"Conclusió: variable amb més pes, {model}",
                (
                    True if an == av else "AVÍS",
                    f"nova {an}, antiga {av}; {deu} de les deu primeres comunes",
                ),
            )
        )
    return sortida


def paritat_5e(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-5e»: els models antics reconstruïts amb el codi nou a la CPU han de
    donar les taules antigues (regla R1); el resultat nou (GPU) es compara per conclusions."""
    import argparse

    from tfm_aml.models import explicabilitat as ex

    argparse.ArgumentParser(prog="bloc5 paritat-5e").parse_args(arguments)
    antic = ruta_antic()
    refeta = ex.RUTA_EXPLICABILITAT / "antic"
    nova = ex.RUTA_EXPLICABILITAT / ETIQUETA
    for carpeta, tasca in ((refeta, "bloc5 explica --antic"), (nova, "bloc5 explica")):
        if not (carpeta / "resum.json").exists():
            raise SystemExit(f"No hi ha {carpeta}: executa abans «{tasca}».")
    comprovacions = []
    claus = {
        "importancia_llarga.csv": (
            "importance_long.csv",
            ["model", "plec", "subconjunt", "variable"],
        ),
        "families.csv": ("families.csv", ["model", "plec", "subconjunt", "familia"]),
    }
    vells = {}
    for nom_nou_fitxer, (nom_antic, ordre) in claus.items():
        a = taula_explicabilitat_antiga(antic, nom_antic).sort(ordre)
        b = pl.read_csv(refeta / nom_nou_fitxer).sort(ordre)
        vells[nom_nou_fitxer] = a
        comprovacions.append(
            (
                f"Codi nou amb els models antics: {nom_nou_fitxer}",
                compara_taules(b, a, {}, TOLERANCIA_MODELS),
            )
        )
    a = taula_explicabilitat_antiga(antic, "examples.csv")
    b = pl.read_csv(refeta / "exemples.csv")
    comprovacions.append(
        (
            "Codi nou amb els models antics: exemples.csv",
            compara_taules(b.drop("principals"), a.drop("principals"), {}, TOLERANCIA_MODELS),
        )
    )
    comprovacions.append(
        ("Codi nou amb els models antics: variables principals", compara_principals(b, a))
    )
    resum_antic = json.loads(
        (antic / "reports" / "explain" / ETIQUETA / "summary.json").read_text()
    )
    resum_refet = json.loads((refeta / "resum.json").read_text(encoding="utf-8"))
    claus_resum = {
        "n_trees": "arbres",
        "n_explained": "explicades",
        "n_alerts": "alertes",
        "n_pos": "positius",
    }
    iguals = all(
        all(cv[k] == cn[v] for k, v in claus_resum.items())
        for cv, cn in zip(resum_antic["checks"], resum_refet["comprovacions"], strict=True)
    )
    error = max(c["error_additiu"] for c in resum_refet["comprovacions"])
    comprovacions.append(
        (
            "Codi nou amb els models antics: arbres, explicades, alertes i positius",
            (iguals, f"{len(resum_refet['comprovacions'])} plecs; error additiu màxim {error:.1e}"),
        )
    )
    resum_nou = json.loads((nova / "resum.json").read_text(encoding="utf-8"))
    error = max(c["error_additiu"] for c in resum_nou["comprovacions"])
    diferencia = max(c["diferencia_puntuacio"] for c in resum_nou["comprovacions"])
    comprovacions.append(
        (
            "Models nous: reconstrucció i additivitat",
            (
                error <= ex.TOLERANCIA_ADDITIVA and diferencia <= ex.TOLERANCIA_PUNTUACIO,
                f"diferència de puntuació màxima {diferencia:.1e}, error additiu màxim {error:.1e}",
            ),
        )
    )
    comprovacions += conclusions_explicabilitat(
        pl.read_csv(nova / "importancia_llarga.csv"),
        pl.read_csv(nova / "families.csv"),
        vells["importancia_llarga.csv"],
        vells["families.csv"],
    )
    return mostra(comprovacions)
