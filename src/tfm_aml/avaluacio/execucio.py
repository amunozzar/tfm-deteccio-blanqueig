"""Bloc 3c: execució d'un model sobre els tres plecs del protocol congelat.

El model només veu les etiquetes de l'entrenament i de la validació; la prova només es puntua.
Els llindars es calculen aquí, amb la validació, i es desen abans de mirar cap etiqueta de prova.
Les referències del protocol són xgb_mini (XGBoost amb les variables mínimes i parada anticipada a
la validació de cada plec, D4), ach (l'indicador del format ACH, la drecera del simulador) i
random (una ordenació aleatòria). Sense un protocol congelat i amb la signatura correcta, res no
s'executa.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from tfm_aml import missatges
from tfm_aml.avaluacio.ablacio import (
    MAXIM_ARBRES,
    RONDES_PARADA,
    dispositiu_real,
    nou_model,
    puntua,
)
from tfm_aml.avaluacio.context import Context, construeix_context
from tfm_aml.avaluacio.metriques import ALERTES_REFERENCIA, ajusta_llindars, llindars_a_json
from tfm_aml.avaluacio.plecs import Plec, fes_plecs
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL, protocol_congelat
from tfm_aml.configuracio import RUTA_DADES_PROCESSADES
from tfm_aml.energia import mesura_emissions

registre = missatges.obte(__name__)

MODELS = ("xgb_mini", "ach", "random")
LLAVORS_PER_DEFECTE = {"xgb_mini": 3, "ach": 1, "random": 1}
RUTA_PUNTUACIONS_PROTOCOL = RUTA_DADES_PROCESSADES / "protocol"


def carpetes(model: str) -> tuple[Path, Path]:
    informes = RUTA_INFORMES_PROTOCOL / ETIQUETA / model
    puntuacions = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model
    informes.mkdir(parents=True, exist_ok=True)
    puntuacions.mkdir(parents=True, exist_ok=True)
    return informes, puntuacions


def info_buida() -> dict:
    return {
        "segons_entrenament": 0.0,
        "segons_puntuacio": 0.0,
        "bytes_model": 0,
        "kg_co2": float("nan"),
        "n_arbres": 0,
        "dispositiu": "cap",
    }


def puntua_xgb(ctx: Context, plec: Plec, llavor: int, tram, dispositiu: str):
    info = info_buida()
    model = nou_model(
        ctx.y[plec.entrenament],
        llavor,
        MAXIM_ARBRES,
        dispositiu,
        early_stopping_rounds=RONDES_PARADA,
    )
    caixa: dict = {}
    inici = time.perf_counter()
    with mesura_emissions("protocol", caixa):
        model.fit(
            ctx.x[plec.entrenament],
            ctx.y[plec.entrenament],
            eval_set=[(ctx.x[plec.validacio], ctx.y[plec.validacio])],
            verbose=False,
        )
    info["segons_entrenament"] = time.perf_counter() - inici
    arbres = int(model.best_iteration) + 1
    rang = (0, arbres)
    s_validacio = puntua(model, ctx.x[plec.validacio], iteration_range=rang)
    inici = time.perf_counter()
    s_prova = puntua(model, ctx.x[plec.prova], iteration_range=rang)
    info["segons_puntuacio"] = time.perf_counter() - inici
    s_tram = puntua(model, ctx.x[tram], iteration_range=rang) if tram is not None else None
    info.update(
        n_arbres=arbres,
        bytes_model=len(model.get_booster().save_raw("ubj")),
        kg_co2=caixa["kg_co2"],
        dispositiu=dispositiu_real(model),
    )
    return s_validacio, s_prova, s_tram, info


def puntua_plec(model: str, llavor: int, ctx: Context, plec: Plec, i: int, tram, dispositiu: str):
    """Puntuacions de validació, de prova i del tram final (només a l'últim plec) i informació."""
    if model == "xgb_mini":
        s_validacio, s_prova, s_tram, info = puntua_xgb(ctx, plec, llavor, tram, dispositiu)
    elif model == "ach":
        info = info_buida()
        inici = time.perf_counter()
        s_validacio = ctx.ach[plec.validacio].astype(float)
        s_prova = ctx.ach[plec.prova].astype(float)
        info["segons_puntuacio"] = time.perf_counter() - inici
        s_tram = ctx.ach[tram].astype(float) if tram is not None else None
    elif model == "random":
        info = info_buida()
        generador = np.random.default_rng([llavor, i])
        s_validacio = generador.random(len(plec.validacio))
        s_prova = generador.random(len(plec.prova))
        s_tram = generador.random(len(tram)) if tram is not None else None
    else:
        raise ValueError(f"Model desconegut: {model}")

    def f32(a: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if a is None else np.asarray(a).astype(np.float32)

    return f32(s_validacio), f32(s_prova), f32(s_tram), info


def completa_info(info, model, llavor, plec: Plec, ctx: Context, llindars) -> dict:
    n_prova = int(len(plec.prova))
    info.update(
        {
            "model": model,
            "llavor": llavor,
            "plec": plec.nom,
            "etiqueta": ETIQUETA,
            "n_entrenament": int(len(plec.entrenament)),
            "positius_entrenament": int(ctx.y[plec.entrenament].sum()),
            "n_validacio": int(len(plec.validacio)),
            "positius_validacio": int(ctx.y[plec.validacio].sum()),
            "n_prova": n_prova,
            "files_per_segon": (n_prova / info["segons_puntuacio"])
            if info["segons_puntuacio"] > 0
            else float("nan"),
            "llindars": llindars_a_json(llindars),
        }
    )
    return info


def executa_model(model: str, llavors: int, dispositiu: str, forca: bool) -> None:
    protocol = protocol_congelat()
    ctx = construeix_context(amb_variables=model == "xgb_mini")
    plecs = fes_plecs(ctx.hores, protocol)
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    informes, puntuacions = carpetes(model)
    registre.info(
        f"Model {model}, protocol {ETIQUETA}, {len(plecs)} plecs, capacitat "
        f"{ALERTES_REFERENCIA:.0f} alertes al dia"
    )
    for llavor in range(llavors):
        for i, plec in enumerate(plecs):
            fitxer = informes / f"{plec.nom}_s{llavor}.json"
            if fitxer.exists() and not forca:
                continue
            ultim = i == len(plecs) - 1
            s_validacio, s_prova, s_tram, info = puntua_plec(
                model, llavor, ctx, plec, i, tram if ultim else None, dispositiu
            )
            llindars = ajusta_llindars(s_validacio, ctx.y[plec.validacio], plec.dies_validacio)
            info = completa_info(info, model, llavor, plec, ctx, llindars)
            vectors = {"validacio": s_validacio, "prova": s_prova}
            if s_tram is not None:
                vectors["tram"] = s_tram
            np.savez_compressed(puntuacions / f"{plec.nom}_s{llavor}.npz", **vectors)
            fitxer.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            registre.info(
                f"  {plec.nom} llavor {llavor}: {info['n_arbres']} arbres, entrenament "
                f"{info['segons_entrenament']:.1f} s ({info['dispositiu']}), llindar de 240 al dia "
                f"{llindars['k240']:.5f}"
            )
            gc.collect()


def executa_protocol(arguments: list[str]) -> int:
    """Tasca «bloc3 executa-protocol»: puntua xgb_mini (3 llavors), ach i random als tres plecs."""
    lector = argparse.ArgumentParser(prog="bloc3 executa-protocol")
    lector.add_argument("--model", choices=MODELS, action="append")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    inici = time.perf_counter()
    for model in opcions.model or list(MODELS):
        executa_model(model, LLAVORS_PER_DEFECTE[model], opcions.dispositiu, opcions.forca)
    registre.info(f"Temps total de l'execució del protocol: {time.perf_counter() - inici:.0f} s")
    return 0
