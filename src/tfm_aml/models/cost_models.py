"""Bloc 8d (D24): cost d'entrenament, de cerca i de puntuació dels models.

  bloc8 cost     una línia per model amb el cost d'un ajust, el de la cerca i el de la puntuació

Cost d'un ajust: entrenament d'una configuració ja triada, mitjana de les llavors 1 a 3 i suma dels
tres plecs. La llavor 0 inclou la cerca de l'XGBoost i la llavor 4 de l'E6 inclou una pausa de la
consola, de manera que totes dues queden fora. Cost de la cerca: l'estudi d'Optuna sencer de la
llavor 0 de l'XGBoost i la suma de la graella de les GNN (D21 i D22), per plec. Puntuació:
microsegons per fila de prova. Les combinacions sumen el cost dels seus components.

Els temps de l'XGBoost no inclouen el càlcul de les variables (ni el del GFP, a l'entorn auxiliar),
i els de les GNN sí que inclouen el mostreig del veïnatge. Per això la puntuació de fora de línia
no és la latència de servei: aquesta es mesura de cap a cap a la plataforma (Bloc 10).
"""

import argparse
import json

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.models.analisi_errors import CARPETA, DECISIO, signatura

registre = missatges.obte(__name__)

MODELS_COST = ("e4_s6", "e4_gfp_alea", "e5", "e5b", "e6")
COMBINACIONS = {"comb_s6_e6": ("e4_s6", "e6"), "comb_alea_e6": ("e4_gfp_alea", "e6")}
GRAELLES = {"e5": "e5", "e6": "e6"}
LLAVORS_COST = (1, 2, 3)
PLECS = ("F1", "F2", "F3")


def info(model: str, llavor: int) -> list[dict]:
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    carpeta = RUTA_INFORMES_PROTOCOL / ETIQUETA / model
    fitxers = [carpeta / f"{p}_s{llavor}.json" for p in PLECS]
    if not all(f.exists() for f in fitxers):
        return []
    return [json.loads(f.read_text(encoding="utf-8")) for f in fitxers]


def cost_ajust(model: str) -> dict:
    """Mitjanes de les llavors de cost (suma dels tres plecs per llavor)."""
    per_llavor = [i for i in (info(model, s) for s in LLAVORS_COST) if i]
    if not per_llavor:
        raise SystemExit(f"No hi ha cap llavor de {LLAVORS_COST} de {model}.")
    entrenament = [sum(x["segons_entrenament"] for x in i) for i in per_llavor]
    puntuacio = [sum(x["segons_puntuacio"] for x in i) for i in per_llavor]
    files = [sum(x["n_prova"] for x in i) for i in per_llavor]
    return {
        "llavors": len(per_llavor),
        "entrenament_s": float(np.mean(entrenament)),
        "entrenament_min_s": float(np.min(entrenament)),
        "entrenament_max_s": float(np.max(entrenament)),
        "us_fila": float(np.mean([1e6 * p / f for p, f in zip(puntuacio, files, strict=True)])),
        "kg_co2": float(np.nanmean([np.nansum([x["kg_co2"] for x in i]) for i in per_llavor])),
        "mb": max(x["bytes_model"] for i in per_llavor for x in i) / 1e6,
        "iteracions": float(np.mean([x["n_arbres"] for i in per_llavor for x in i])),
    }


def cost_cerca(model: str) -> list[float]:
    """Segons de la cerca de cada plec (llavor 0)."""
    if model in GRAELLES:
        from tfm_aml.avaluacio.protocol import ETIQUETA
        from tfm_aml.models.escala import RUTA_PROVES

        segons = []
        for p in PLECS:
            ruta = RUTA_PROVES / ETIQUETA / GRAELLES[model] / f"{p}_proves.csv"
            segons.append(float(pl.read_csv(ruta)["segons"].sum()) if ruta.exists() else np.nan)
        return segons
    i = info(model, 0)
    if not i or not i[0].get("proves"):
        return [np.nan] * len(PLECS)
    return [float(x["segons_entrenament"]) for x in i]


def suma(components: list[dict]) -> dict:
    claus = ("entrenament_s", "entrenament_min_s", "entrenament_max_s", "us_fila", "kg_co2", "mb")
    resultat = {c: float(sum(x[c] for x in components)) for c in claus}
    resultat["llavors"] = min(x["llavors"] for x in components)
    resultat["iteracions"] = float("nan")
    return resultat


def files_cost() -> list[dict]:
    files = {}
    for model in MODELS_COST:
        files[model] = {**cost_ajust(model), "cerca_s": cost_cerca(model)}
    for nom, components in COMBINACIONS.items():
        files[nom] = {
            **suma([files[c] for c in components]),
            "cerca_s": list(np.sum([files[c]["cerca_s"] for c in components], axis=0)),
        }
    return [{"model": m, **v} for m, v in files.items()]


def text_cerca(cerca: list[float]) -> str:
    if np.all(np.isnan(cerca)):
        return "sense cerca pròpia"
    per_plec = " ".join(f"{p}={c:.0f}" for p, c in zip(PLECS, cerca, strict=True))
    return f"cerca {np.nansum(cerca):.0f} s ({per_plec})"


def linia(f: dict, referencia: dict) -> str:
    return (
        f"  {f['model']} ({f['llavors']} llavors): un ajust {f['entrenament_s']:.0f} s "
        f"[{f['entrenament_min_s']:.0f}, {f['entrenament_max_s']:.0f}], "
        f"{f['entrenament_s'] / referencia['entrenament_s']:.1f} vegades e4_s6; iteracions "
        f"{f['iteracions']:.1f}; {text_cerca(f['cerca_s'])}; puntuació "
        f"{f['us_fila']:.2f} µs per fila ({f['us_fila'] / referencia['us_fila']:.1f} vegades "
        f"e4_s6); mida {f['mb']:.2f} MB; kg de CO2 d'un ajust {f['kg_co2']:.2e}"
    )


def cost(arguments: list[str]) -> int:
    """Tasca «bloc8 cost»."""
    argparse.ArgumentParser(prog="bloc8 cost").parse_args(arguments)
    from tfm_aml.avaluacio.informe_protocol import Informe
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    files = files_cost()
    referencia = next(f for f in files if f["model"] == "e4_s6")
    informe = Informe()
    informe(
        f"E. Cost dels models (llavors {', '.join(map(str, LLAVORS_COST))}; un ajust és la suma "
        "dels tres plecs; la cerca és la de la llavor 0)"
    )
    for f in files:
        informe(linia(f, referencia))
    informe(
        "  Els temps de l'XGBoost no inclouen el càlcul de les variables ni el del GFP; els de les "
        "GNN inclouen el mostreig del veïnatge."
    )
    CARPETA.mkdir(parents=True, exist_ok=True)
    taula = pl.DataFrame(
        [{k: v for k, v in f.items() if k != "cerca_s"} for f in files]
    ).with_columns(pl.Series("cerca_s", [float(np.nansum(f["cerca_s"])) for f in files]))
    taula.write_csv(CARPETA / "cost.csv")
    (CARPETA / "cost.txt").write_text("\n".join(informe.linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {CARPETA} (cost.txt i cost.csv)")
    return 0
