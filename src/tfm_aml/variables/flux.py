"""Bloc 4b: paritat entre la versió fora de línia i el flux (vector de variables i puntuació).

Per a cada delta (1, 5, 15 min i 1 h), sobre les primeres «hores-tram» hores de dades, es calcula
la matriu fora de línia i es fa passar el mateix tram pel bucle de servei (estat anterior, puntua,
actualitza). Es comparen les variables i les puntuacions d'un model XGBoost petit entrenat amb la
matriu fora de línia (np.allclose amb rtol 1e-5 i atol 1e-6, NaN iguals i el mateix patró de NaN).
Amb delta = 60 s es comprova també que la versió per lots reprodueix exactament la matriu desada
del Bloc 4a.

Les etiquetes només entrenen el model de joguina de la comprovació de puntuacions: és una prova
de programari, no un experiment.
"""

import argparse
import json
import time
from datetime import timedelta

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.variables import especificacio, matriu
from tfm_aml.variables import microlots as ml

registre = missatges.obte(__name__)

RTOL, ATOL = 1e-5, 1e-6
RUTA_MICROLOTS = RUTA_INFORMES / "microlots"


def compara(a: np.ndarray, b: np.ndarray, noms) -> dict:
    """Compara dues matrius columna a columna; el patró de NaN ha de coincidir."""
    nan_diferent = [
        c for j, c in enumerate(noms) if not np.array_equal(np.isnan(a[:, j]), np.isnan(b[:, j]))
    ]
    lluny = [
        c
        for j, c in enumerate(noms)
        if not np.allclose(a[:, j], b[:, j], rtol=RTOL, atol=ATOL, equal_nan=True)
    ]
    with np.errstate(invalid="ignore"):
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    maxima = float(np.nanmax(d)) if d.size and not np.isnan(d).all() else 0.0
    return {
        "dolentes": sorted(set(nan_diferent + lluny)),
        "diferencia_maxima": maxima,
        "exactes": bool(np.array_equal(a, b, equal_nan=True)),
    }


def paritat_delta(
    taula, etiquetes, finestres, delta, arbres, dispositiu, desada=None, fabrica=None
) -> dict:
    """Paritat d'un delta: variables fora de línia contra flux i, si hi ha model, puntuacions.

    fabrica(y, llavor, arbres, dispositiu) construeix el model (per defecte, el XGBoost petit de
    l'ablació); ha de tenir fit i predict_proba."""
    from tfm_aml.avaluacio.ablacio import nou_model, puntua

    fora = ml.construeix_per_lots(taula, finestres, delta)
    columnes = [c for c in fora.columns if c != "id_transaccio"]
    x_fora = fora.select(columnes).to_numpy()
    resultat: dict = {"delta_s": delta, "files": taula.height, "desada_dolentes": None}
    if desada is not None and delta == ml.DELTA_REFERENCIA:
        s = (
            fora.select("id_transaccio")
            .join(desada.select(["id_transaccio", *columnes]), on="id_transaccio", how="left")
            .sort("id_transaccio")
        )
        resultat["desada_dolentes"] = (
            compara(x_fora, s.select(columnes).to_numpy(), columnes)["dolentes"]
            if s.height == fora.height
            else ["files"]
        )
    model = None
    if etiquetes is not None and 2 <= int(etiquetes.sum()) < len(etiquetes):
        model = (fabrica or nou_model)(etiquetes, 0, arbres, dispositiu)
        model.fit(x_fora, etiquetes, verbose=False)
    inici = time.perf_counter()
    servei = ml.serveix(taula, finestres, delta, model)
    segons = time.perf_counter() - inici
    ordre = np.argsort(servei["id_transaccio"], kind="stable")
    x_flux = servei["X"][ordre]
    if not np.array_equal(servei["id_transaccio"][ordre], fora["id_transaccio"].to_numpy()):
        raise AssertionError("Els identificadors del flux no coincideixen amb els de la matriu.")
    resultat.update(
        {
            "variables": compara(x_fora, x_flux, columnes),
            "segons": segons,
            "tx_per_s": taula.height / segons if segons > 0 else float("nan"),
            "lots": int(len(servei["mides"])),
            "p95_lot_s": float(np.percentile(servei["temps"], 95)) if len(servei["temps"]) else 0.0,
        }
    )
    if model is not None:
        s_fora = puntua(model, x_fora)
        s_flux = servei["puntuacions"][ordre]
        resultat["puntuacions"] = {
            "properes": bool(np.allclose(s_fora, s_flux, rtol=RTOL, atol=ATOL)),
            "diferencia_maxima": (
                float(np.max(np.abs(s_fora.astype(np.float64) - s_flux.astype(np.float64))))
                if len(s_fora)
                else 0.0
            ),
        }
    else:
        resultat["puntuacions"] = None
    resultat["correcta"] = (
        not resultat["variables"]["dolentes"]
        and not resultat["desada_dolentes"]
        and (resultat["puntuacions"] is None or resultat["puntuacions"]["properes"])
    )
    return resultat


def flux(arguments: list[str]) -> int:
    """Tasca «bloc4 flux»."""
    lector = argparse.ArgumentParser(prog="bloc4 flux")
    lector.add_argument("--hores-tram", type=float, default=36.0)
    lector.add_argument("--deltas", default=",".join(str(d) for d in ml.DELTAS))
    lector.add_argument("--arbres", type=int, default=30)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    from tfm_aml.eda.comu import carrega_taula

    finestres = especificacio.finestres()
    deltas = [ml.comprova_delta(int(x)) for x in opcions.deltas.split(",")]
    completa = (
        carrega_taula()
        .select(*matriu.COLUMNES_ENTRADA, pl.col("is_laundering").alias("y"))
        .sort("id_transaccio")
    )
    t0 = completa["timestamp"].min()
    tram = completa.filter(pl.col("timestamp") < t0 + timedelta(hours=opcions.hores_tram))
    etiquetes = tram["y"].to_numpy().astype(np.int8)
    taula = tram.select(matriu.COLUMNES_ENTRADA)
    desada = pl.read_parquet(matriu.RUTA_MATRIU) if matriu.RUTA_MATRIU.exists() else None
    registre.info(
        f"Tram: {taula.height} transaccions (origen + {opcions.hores_tram:g} h); finestres "
        f"{list(finestres)}; {len(matriu.columnes_variables(finestres))} variables; "
        f"model de comprovació a {opcions.dispositiu}"
    )
    resultats, fallen = [], []
    for delta in deltas:
        r = paritat_delta(
            taula, etiquetes, finestres, delta, opcions.arbres, opcions.dispositiu, desada
        )
        resultats.append(r)
        v = r["variables"]
        linia = (
            f"delta {delta} s, {r['lots']} lots: variables "
            f"{'idèntiques' if v['exactes'] else 'properes'} "
            f"(diferència màxima {v['diferencia_maxima']:.2e})"
        )
        if r["puntuacions"] is not None:
            linia += f"; puntuacions: diferència màxima {r['puntuacions']['diferencia_maxima']:.2e}"
        registre.info(linia)
        registre.info(
            f"  flux: {r['segons']:.0f} s, {r['tx_per_s']:.0f} transaccions per segon, "
            f"p95 per lot {r['p95_lot_s'] * 1000:.1f} ms"
        )
        if r["desada_dolentes"] is not None:
            registre.info(
                "  matriu del Bloc 4a (delta 60 s): "
                + ("idèntica" if not r["desada_dolentes"] else f"FALLA a {r['desada_dolentes']}")
            )
        if not r["correcta"]:
            fallen.append(delta)
            registre.info(f"  FALLA: variables {v['dolentes']}; puntuacions {r['puntuacions']}")
    RUTA_MICROLOTS.mkdir(parents=True, exist_ok=True)
    (RUTA_MICROLOTS / "paritat_flux.json").write_text(
        json.dumps(
            {
                "hores_tram": opcions.hores_tram,
                "dispositiu": opcions.dispositiu,
                "resultats": resultats,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    if fallen:
        registre.info(f"PARITAT DEL FLUX: FALLA per a delta {fallen}")
        return 1
    registre.info(
        "PARITAT DEL FLUX: correcta (fora de línia i flux coincideixen en variables i "
        "puntuacions per a tots els delta)"
    )
    return 0
