"""Bloc 3a: experiment d'ablació de particions amb XGBoost i les variables mínimes.

Per a cada esquema i llavor s'entrena el model xgb_mini, es puntua la seva pròpia validació
(estimació interna) i la prova cronològica (estimació honesta), i es desen les mètriques i les
puntuacions del nucli de la prova. El nombre d'arbres es calibra una sola vegada per etiqueta,
amb parada anticipada sobre la validació de S1, com al Bloc 4 antic.

Els models s'entrenen a la GPU (device = cuda, entrada D0). Amb --dispositiu cpu es poden
entrenar a la CPU per diagnosticar una diferència amb el projecte antic (regla R3).
"""

import argparse
import gc
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.context import Context, construeix_context
from tfm_aml.avaluacio.esquemes import ESQUEMES, particio_esquema
from tfm_aml.avaluacio.ordenacio import metriques_bloc
from tfm_aml.configuracio import RUTA_DADES_PROCESSADES, RUTA_INFORMES
from tfm_aml.energia import mesura_emissions

registre = missatges.obte(__name__)

RUTA_ABLACIO = RUTA_INFORMES / "ablacio"
RUTA_PUNTUACIONS = RUTA_DADES_PROCESSADES / "ablacio"
PARAMETRES = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
}
MAXIM_ARBRES = 800
RONDES_PARADA = 50
# Etiqueta principal i les quatre sensibilitats del Bloc 4 antic.
ETIQUETES: dict[str, dict[str, Any]] = {
    "arrencada24": {"hores": None, "excloses": [], "esquemes": ESQUEMES, "llavors": 5},
    "arrencada0": {"hores": 0, "excloses": [], "esquemes": ["S1", "S2"], "llavors": 3},
    "arrencada48": {"hores": 48, "excloses": [], "esquemes": ["S1", "S2"], "llavors": 3},
    "sense_dreceres": {
        "hores": None,
        "excloses": ["g1_format", "g1_moneda_pagada", "g1_moneda_diferent"],
        "esquemes": ["S1", "S2"],
        "llavors": 3,
    },
    "sense_hora": {
        "hores": None,
        "excloses": ["g1_hora_sin", "g1_hora_cos"],
        "esquemes": ["S1", "S2"],
        "llavors": 3,
    },
}


def nou_model(y_entrenament: np.ndarray, llavor: int, arbres: int, dispositiu: str, **extra):
    """XGBoost amb els paràmetres de xgb_mini i el pes dels positius igual a negatius/positius."""
    import xgboost as xgb

    pes = float((y_entrenament == 0).sum() / max(int((y_entrenament == 1).sum()), 1))
    return xgb.XGBClassifier(
        n_estimators=arbres,
        scale_pos_weight=pes,
        random_state=llavor,
        eval_metric="aucpr",
        device=dispositiu,
        **PARAMETRES,
        **extra,
    )


def dispositiu_real(model) -> str:
    """Dispositiu que XGBoost ha fet servir de debò (si no troba la GPU, passa a la CPU)."""
    configuracio = json.loads(model.get_booster().save_config())
    return configuracio["learner"]["generic_param"]["device"]


def puntua(model, x: np.ndarray, **opcions) -> np.ndarray:
    """Probabilitat de la classe positiva. Amb el model a la GPU i les dades a la CPU, XGBoost
    avisa que fa la predicció per un altre camí; el resultat és el mateix i l'avís s'amaga."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.predict_proba(x, **opcions)[:, 1]


def calibra_arbres(ctx: Context, carpeta: Path, dispositiu: str, forca: bool) -> int:
    """Nombre d'arbres per parada anticipada a la validació de S1 (es desa i es reaprofita)."""
    fitxer = carpeta / "calibratge.json"
    if fitxer.exists() and not forca:
        return int(json.loads(fitxer.read_text(encoding="utf-8"))["n_arbres"])
    entrenament, validacio = particio_esquema("S1", 0, ctx, 0.0)
    model = nou_model(
        ctx.y[entrenament], 0, MAXIM_ARBRES, dispositiu, early_stopping_rounds=RONDES_PARADA
    )
    model.fit(
        ctx.x[entrenament],
        ctx.y[entrenament],
        eval_set=[(ctx.x[validacio], ctx.y[validacio])],
        verbose=False,
    )
    contingut = {
        "n_arbres": int(model.best_iteration) + 1,
        "maxim_arbres": MAXIM_ARBRES,
        "parametres": PARAMETRES,
        "dispositiu": dispositiu_real(model),
    }
    fitxer.write_text(json.dumps(contingut, indent=2) + "\n", encoding="utf-8")
    return contingut["n_arbres"]


def referencies_prova(ctx: Context) -> dict[str, Any]:
    nucli = np.flatnonzero(ctx.univers & ctx.es_prova & ctx.nucli)
    completa = np.flatnonzero(ctx.univers & ctx.es_prova)
    y = ctx.y[nucli]
    return {
        "nucli": nucli,
        "completa": completa,
        "nucli_dins_completa": ctx.nucli[completa],
        "pi_nucli": float(y.mean()),
        "pi_nucli_ach": float(y[ctx.ach[nucli]].mean()),
    }


def registre_base(etiqueta, esquema, llavor, ctx, arbres, entrenament, validacio) -> dict:
    return {
        "esquema": esquema,
        "llavor": llavor,
        "etiqueta": etiqueta,
        "arrencada": ctx.arrencada,
        "n_arbres": arbres,
        "n_entrenament": int(len(entrenament)),
        "positius_entrenament": int(ctx.y[entrenament].sum()),
        "prevalenca_entrenament": float(ctx.y[entrenament].mean()),
        "n_validacio": int(len(validacio)),
        "positius_validacio": int(ctx.y[validacio].sum()),
        "prevalenca_validacio": float(ctx.y[validacio].mean()),
    }


def avalua(ctx: Context, ref: dict, validacio, s_validacio, s_completa) -> tuple[dict, np.ndarray]:
    s_nucli = s_completa[ref["nucli_dins_completa"]]
    pi, pi_ach = ref["pi_nucli"], ref["pi_nucli_ach"]
    resultat = {}
    blocs = [
        ("interna", s_validacio, validacio, pi, pi_ach, None),
        ("prova_nucli", s_nucli, ref["nucli"], pi, pi_ach, None),
        ("prova_completa", s_completa, ref["completa"], None, None, ()),
    ]
    for prefix, s, index, p, p_ach, pressupostos in blocs:
        opcions = {} if pressupostos is None else {"pressupostos": pressupostos}
        resultat.update(
            metriques_bloc(
                prefix,
                s,
                ctx.y[index],
                ctx.ach[index],
                ctx.amb_intent[index],
                ctx.alertes_per_fila,
                p,
                p_ach,
                **opcions,
            )
        )
    return resultat, s_nucli


def entrena_i_puntua(ctx, ref, esquema, llavor, arbres, fraccio, dispositiu, etiqueta):
    entrenament, validacio = particio_esquema(esquema, llavor, ctx, fraccio)
    model = nou_model(ctx.y[entrenament], llavor, arbres, dispositiu)
    caixa: dict = {}
    inici = time.perf_counter()
    with mesura_emissions("ablacio", caixa):
        model.fit(ctx.x[entrenament], ctx.y[entrenament], verbose=False)
    segons = time.perf_counter() - inici
    s_validacio = puntua(model, ctx.x[validacio])
    s_completa = puntua(model, ctx.x[ref["completa"]])
    resultat = registre_base(etiqueta, esquema, llavor, ctx, arbres, entrenament, validacio)
    resultat.update(
        {
            "segons_entrenament": segons,
            "kg_co2": caixa["kg_co2"],
            "dispositiu": dispositiu_real(model),
        }
    )
    metriques, s_nucli = avalua(ctx, ref, validacio, s_validacio, s_completa)
    resultat.update(metriques)
    return resultat, s_nucli


def executa_etiqueta(etiqueta: str, dispositiu: str, forca: bool) -> None:
    """Entrena i avalua tots els esquemes i llavors d'una etiqueta."""
    config = ETIQUETES[etiqueta]
    ctx = construeix_context(config["hores"], config["excloses"])
    carpeta, puntuacions = RUTA_ABLACIO / etiqueta, RUTA_PUNTUACIONS / etiqueta
    carpeta.mkdir(parents=True, exist_ok=True)
    puntuacions.mkdir(parents=True, exist_ok=True)
    ref = referencies_prova(ctx)
    arbres = calibra_arbres(ctx, carpeta, dispositiu, forca)
    entrenament, validacio = particio_esquema("S1", 0, ctx, 0.0)
    fraccio = len(entrenament) / (len(entrenament) + len(validacio))
    registre.info(
        f"{etiqueta}: arrencada {ctx.arrencada} h, {len(ctx.variables)} variables, "
        f"prova nucli {len(ref['nucli'])} files i {int(ctx.y[ref['nucli']].sum())} positius, "
        f"{arbres} arbres, fracció d'entrenament {fraccio:.3f}"
    )
    for esquema in config["esquemes"]:
        for llavor in range(config["llavors"]):
            fitxer = carpeta / f"{esquema}_s{llavor}.json"
            if fitxer.exists() and not forca:
                continue
            resultat, s_nucli = entrena_i_puntua(
                ctx, ref, esquema, llavor, arbres, fraccio, dispositiu, etiqueta
            )
            np.save(
                puntuacions / f"prova_nucli_{esquema}_s{llavor}.npy", s_nucli.astype(np.float32)
            )
            fitxer.write_text(json.dumps(resultat, indent=2) + "\n", encoding="utf-8")
            registre.info(
                f"  {esquema} llavor {llavor}: AP std interna {resultat['interna_ap_std']:.4f}, "
                f"prova nucli {resultat['prova_nucli_ap_std']:.4f} "
                f"({resultat['segons_entrenament']:.1f} s, {resultat['dispositiu']})"
            )
            gc.collect()


def llegeix_resultats(etiqueta: str) -> pl.DataFrame:
    fitxers = sorted((RUTA_ABLACIO / etiqueta).glob("S*_s*.json"))
    files = [json.loads(f.read_text(encoding="utf-8")) for f in fitxers]
    return pl.DataFrame(files, infer_schema_length=None)


def ablacio(arguments: list[str]) -> int:
    """Tasca «bloc3 ablacio»: entrena l'ablació principal i les quatre sensibilitats."""
    lector = argparse.ArgumentParser(prog="bloc3 ablacio")
    lector.add_argument("--etiqueta", choices=list(ETIQUETES), action="append")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    inici = time.perf_counter()
    for etiqueta in opcions.etiqueta or list(ETIQUETES):
        executa_etiqueta(etiqueta, opcions.dispositiu, opcions.forca)
    registre.info(f"Temps total de l'ablació: {time.perf_counter() - inici:.0f} s")
    return 0
