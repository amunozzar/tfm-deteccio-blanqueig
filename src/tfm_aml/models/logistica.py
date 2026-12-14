"""Bloc 5a: E1, regressió logística regularitzada (L2) amb les variables del grup 1.

Preprocés: imputació per la mediana i estandardització (numèriques), les binàries passen tal com
són i els codis de format i de moneda es transformen en indicadors (one-hot). Tot s'ajusta només
amb les files d'entrenament del plec. L'únic hiperparàmetre és la inversa de la regularització C;
es tria per plec amb l'AP de la validació del mateix plec (mai amb la d'un altre plec, perquè la
validació de F2 i F3 és el període de prova de F1 i F2). Després no es torna a ajustar amb
entrenament i validació. No es fan servir pesos de classe: l'ordenació no en depèn, i els pesos
canviarien la calibració que es mesura més endavant (King i Zeng, 2001).
"""

import time
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tfm_aml.variables.transaccionals import GRUP1

NUMERIQUES = ("g1_log_import", "g1_hora_sin", "g1_hora_cos", "g1_log_diferencia_import")
BINARIES = ("g1_moneda_diferent", "g1_mateix_banc", "g1_autobucle", "g1_import_rodo")
CATEGORIQUES = ("g1_format", "g1_moneda_pagada")
GRAELLA_C = (0.01, 0.1, 1.0)
MAXIM_ITERACIONS = 1000


def columnes() -> list[str]:
    """Ordre de les columnes d'entrada (el del grup 1)."""
    return list(GRUP1)


def construeix(c: float, noms=None) -> Pipeline:
    noms = columnes() if noms is None else list(noms)
    desconegudes = [n for n in noms if n not in NUMERIQUES + BINARIES + CATEGORIQUES]
    if desconegudes:
        raise ValueError(f"L'E1 només fa servir el grup 1; columnes no admeses: {desconegudes}")

    def index(grup) -> list[int]:
        return [noms.index(n) for n in grup if n in noms]

    numeriques = Pipeline(
        [("imputacio", SimpleImputer(strategy="median")), ("escala", StandardScaler())]
    )
    preproces = ColumnTransformer(
        [
            ("num", numeriques, index(NUMERIQUES)),
            ("bin", "passthrough", index(BINARIES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                index(CATEGORIQUES),
            ),
        ],
        sparse_threshold=0.0,
    )
    model = LogisticRegression(C=float(c), solver="lbfgs", max_iter=MAXIM_ITERACIONS)
    return Pipeline([("preproces", preproces), ("logistica", model)])


def ajusta_un(x, y, c: float, noms=None) -> dict:
    """Ajusta amb les files donades (només entrenament)."""
    y = np.asarray(y)
    if y.min() == y.max():
        raise ValueError("L'entrenament ha de tenir positius i negatius.")
    model = construeix(c, noms)
    inici = time.perf_counter()
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        model.fit(x, y)
    iteracions = int(np.max(model.named_steps["logistica"].n_iter_))
    no_convergeix = any(issubclass(a.category, ConvergenceWarning) for a in avisos)
    return {
        "model": model,
        "C": float(c),
        "iteracions": iteracions,
        "convergit": (not no_convergeix) and iteracions < MAXIM_ITERACIONS,
        "segons": time.perf_counter() - inici,
    }


def puntua(model, x) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def millor(resultats: list[dict]) -> int:
    """Índex del millor: AP de validació més alta; en cas d'empat, la C més petita."""
    clau_millor, index = None, 0
    for i, r in enumerate(resultats):
        clau = (r["ap_validacio"], -r["C"])
        if clau_millor is None or clau > clau_millor:
            clau_millor, index = clau, i
    return index


def tria(x_e, y_e, x_v, y_v, graella=GRAELLA_C, noms=None, avis=None) -> dict:
    """Ajusta una vegada per cada C amb l'entrenament i tria per l'AP de la validació. Retorna el
    millor model (sense tornar-lo a ajustar), les puntuacions de validació i tota la graella."""
    ajustos = []
    for c in graella:
        r = ajusta_un(x_e, y_e, c, noms)
        r["s_validacio"] = puntua(r["model"], x_v)
        r["ap_validacio"] = float(average_precision_score(y_v, r["s_validacio"]))
        if avis:
            avis(
                f"    C {c:g}: AP de validació {r['ap_validacio']:.4f}, {r['iteracions']} "
                f"iteracions, convergit {r['convergit']}, {r['segons']:.0f} s"
            )
        ajustos.append(r)
    m = ajustos[millor(ajustos)]
    return {
        "model": m["model"],
        "C": m["C"],
        "s_validacio": m["s_validacio"],
        "iteracions": m["iteracions"],
        "convergit": m["convergit"],
        "segons": float(sum(r["segons"] for r in ajustos)),
        "graella": [
            {k: v for k, v in r.items() if k not in ("model", "s_validacio")} for r in ajustos
        ],
    }
