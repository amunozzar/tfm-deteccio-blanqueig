"""Bloc 0: comprovacions de l'entorn, prova de velocitat de la GPU i fitxer de versions."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np

from tfm_aml import missatges
from tfm_aml.configuracio import ARREL, RUTA_DADES_ORIGINALS, carrega_yaml, ruta_antic

registre = missatges.obte(__name__)

Resultat = tuple[str, str, str]  # (estat, element, detall); estat és OK, AVÍS o ERROR


# Comprovacions individuals


def llegeix_requisits(ruta: Path) -> dict[str, str]:
    """Llegeix un fitxer de requisits amb línies «nom==versió» i en retorna el diccionari."""
    requisits = {}
    for linia in ruta.read_text(encoding="utf-8").splitlines():
        linia = linia.split("#", 1)[0].strip()
        if "==" in linia:
            nom, versio = linia.split("==", 1)
            requisits[nom.strip().lower()] = versio.strip()
    return requisits


def comprova_python(esperada: str) -> Resultat:
    actual = platform.python_version()
    estat = "OK" if actual.startswith(esperada + ".") else "ERROR"
    return estat, "Python", f"{actual} (s'esperava la {esperada})"


def comprova_biblioteques(requisits: dict[str, str]) -> list[Resultat]:
    resultats = []
    for nom, esperada in sorted(requisits.items()):
        try:
            actual = metadata.version(nom)
        except metadata.PackageNotFoundError:
            resultats.append(("ERROR", nom, f"no instal·lada (s'esperava la {esperada})"))
            continue
        estat = "OK" if actual == esperada else "ERROR"
        resultats.append((estat, nom, f"{actual} (s'esperava la {esperada})"))
    return resultats


def comprova_consola() -> Resultat:
    codificacio = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
    estat = "OK" if codificacio == "utf8" else "AVÍS"
    return estat, "Consola", f"codificació {sys.stdout.encoding}"


def comprova_dades(fitxers: list[str]) -> Resultat:
    falten = [nom for nom in fitxers if not (RUTA_DADES_ORIGINALS / nom).is_file()]
    if falten:
        return "AVÍS", "Dades d'IBM", f"falten a data/raw: {', '.join(falten)}"
    return "OK", "Dades d'IBM", f"{len(fitxers)} fitxers a data/raw"


def comprova_antic() -> Resultat:
    ruta = ruta_antic()
    if not (ruta / "data" / "processed").is_dir():
        return "AVÍS", "Projecte antic", f"no es troba a {ruta} (cal per comprovar la paritat)"
    return "OK", "Projecte antic", str(ruta)


def comprova_disc(minim_gb: float) -> Resultat:
    lliure = shutil.disk_usage(ARREL).free / 1024**3
    estat = "OK" if lliure >= minim_gb else "AVÍS"
    return estat, "Disc", f"{lliure:.0f} GB lliures (mínim recomanat {minim_gb:.0f} GB)"


def nom_targeta() -> str:
    """Nom de la GPU segons nvidia-smi, o text buit si no n'hi ha cap."""
    if shutil.which("nvidia-smi") is None:
        return ""
    sortida = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return sortida.stdout.strip().splitlines()[0] if sortida.returncode == 0 else ""


def dispositiu_xgboost() -> str:
    """Entrena un model minúscul amb device = cuda i retorna el dispositiu que ha fet servir.

    Si no hi ha cap GPU disponible, XGBoost passa a la CPU sense donar cap error; per això es
    consulta la configuració del model entrenat en lloc de confiar en el paràmetre demanat.
    """
    import xgboost as xgb

    generador = np.random.default_rng(0)
    x = generador.random((2000, 5), dtype=np.float32)
    dades = xgb.DMatrix(x, label=(x[:, 0] > 0.5).astype(np.int8))
    parametres = {"device": "cuda", "tree_method": "hist", "objective": "binary:logistic"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = xgb.train(parametres, dades, num_boost_round=3)
    return json.loads(model.save_config())["learner"]["generic_param"]["device"]


def comprova_gpu() -> list[Resultat]:
    import xgboost as xgb

    targeta = nom_targeta()
    resultats = [("OK" if targeta else "AVÍS", "GPU", targeta or "no s'ha trobat nvidia-smi")]
    if not xgb.build_info().get("USE_CUDA", False):
        return resultats + [("ERROR", "XGBoost amb CUDA", "aquesta versió no admet la GPU")]
    dispositiu = dispositiu_xgboost()
    estat = "OK" if dispositiu.startswith("cuda") else ("ERROR" if targeta else "AVÍS")
    return resultats + [(estat, "XGBoost a la GPU", f"dispositiu utilitzat: {dispositiu}")]


# Tasques


def comprova_entorn(arguments: list[str]) -> int:
    """Tasca «bloc0 entorn»: escriu una línia per comprovació i retorna 1 si hi ha errors."""
    configuracio = carrega_yaml("entorn.yaml")
    resultats = [comprova_python(configuracio["python"])]
    resultats += comprova_biblioteques(llegeix_requisits(ARREL / "requirements.txt"))
    resultats += [
        comprova_consola(),
        comprova_dades(configuracio["fitxers_dades"]),
        comprova_antic(),
        comprova_disc(configuracio["espai_minim_gb"]),
    ]
    resultats += comprova_gpu()
    for estat, element, detall in resultats:
        registre.info(f"[{estat}] {element}: {detall}")
    errors = sum(estat == "ERROR" for estat, _, _ in resultats)
    avisos = sum(estat == "AVÍS" for estat, _, _ in resultats)
    if errors:
        registre.info(f"L'entorn té errors. Errors: {errors}. Avisos: {avisos}.")
        return 1
    registre.info(f"Entorn correcte. Avisos: {avisos}.")
    return 0


def dades_sintetiques(files: int, variables: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Dades aleatòries amb una classe positiva minoritària, només per mesurar temps."""
    generador = np.random.default_rng(0)
    x = generador.standard_normal((files, variables), dtype=np.float32)
    logit = x[:, :5] @ np.array([1.5, -1.0, 0.8, 0.5, -0.7], dtype=np.float32) - 4.0
    y = (generador.random(files) < 1.0 / (1.0 + np.exp(-logit))).astype(np.int8)
    return x, y


def entrena_i_cronometra(x: np.ndarray, y: np.ndarray, dispositiu: str, rondes: int) -> tuple:
    """Entrena XGBoost en un dispositiu i en retorna el temps en segons i l'AP sobre x."""
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    parametres = {
        "device": dispositiu,
        "tree_method": "hist",
        "objective": "binary:logistic",
        "max_depth": 6,
        "eta": 0.1,
        "seed": 0,
    }
    dades = xgb.QuantileDMatrix(x, label=y)
    inici = time.perf_counter()
    model = xgb.train(parametres, dades, num_boost_round=rondes)
    segons = time.perf_counter() - inici
    return segons, float(average_precision_score(y, model.predict(xgb.DMatrix(x))))


def compara_cpu_gpu(arguments: list[str]) -> int:
    """Tasca «bloc0 gpu»: compara el temps d'entrenament d'XGBoost a la CPU i a la GPU."""
    lector = argparse.ArgumentParser(prog="bloc0 gpu")
    lector.add_argument("--files", type=int, default=1_000_000)
    lector.add_argument("--rondes", type=int, default=200)
    opcions = lector.parse_args(arguments)
    if not dispositiu_xgboost().startswith("cuda"):
        registre.info("[ERROR] XGBoost no troba cap GPU; no es pot fer la comparació.")
        return 1
    x, y = dades_sintetiques(opcions.files)
    registre.info(f"Dades: {opcions.files} files, 50 variables, {int(y.sum())} positius.")
    entrena_i_cronometra(x[:10000], y[:10000], "cuda", 5)  # escalfament de la GPU
    temps = {}
    for dispositiu in ("cpu", "cuda"):
        segons, ap = entrena_i_cronometra(x, y, dispositiu, opcions.rondes)
        temps[dispositiu] = segons
        registre.info(f"{dispositiu.upper()}: {segons:.1f} s, AP sobre l'entrenament {ap:.4f}")
    registre.info(f"La GPU és {temps['cpu'] / temps['cuda']:.1f} vegades més ràpida que la CPU.")
    return 0


def bloqueja_versions(arguments: list[str]) -> int:
    """Tasca «bloc0 bloqueja»: escriu requirements-lock.txt amb les versions instal·lades."""
    sortida = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
        capture_output=True,
        text=True,
        check=True,
    )
    linies = sorted(
        (linia.strip() for linia in sortida.stdout.splitlines() if "==" in linia),
        key=str.lower,
    )
    (ARREL / "requirements-lock.txt").write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit requirements-lock.txt amb {len(linies)} paquets.")
    return 0
