"""Bloc 5a: E0, motor de regles transparent definit en YAML i ajustat sense etiquetes.

Una regla és una conjunció («totes») o una disjunció («alguna») de condicions sobre columnes d'una
sola fila: variables de la pròpia transacció o de finestres estrictament anteriors (matriu del
Bloc 4a). Una condició té una d'aquestes tres formes:

  {columna: import_pagat_usd, op: ">=", valor: 10000.0}   llindar fix
  {columna: import_pagat_usd, op: ">=", q: 0.9999}        llindar = quantil q de la columna a
                                                          l'entrenament de F1 (amb mult i minim
                                                          opcionals)
  {columna: payment_format, en: [Bitcoin, Cash]}          pertinença a un conjunt

El motor no veu mai les etiquetes: només pot fer servir les columnes de PERMESES (cap etiqueta,
identificador ni marca de temps) i els llindars es calculen només amb les files d'entrenament del
plec F1, una sola vegada. El fitxer ajustat porta la seva signatura SHA-256, i D10 la registra:
l'avaluació es nega a funcionar si la signatura no coincideix amb la del registre. La puntuació
d'una fila és la suma dels pesos de les regles que s'hi activen (pesos iguals, Dawes, 1979).
"""

import copy
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import yaml

from tfm_aml.avaluacio.metriques import ALERTES_REFERENCIA
from tfm_aml.configuracio import RUTA_CONFIGS
from tfm_aml.variables.matriu import columnes_variables

RUTA_REGLES = RUTA_CONFIGS / "regles.yaml"
DECISIO = "D10"
OPERADORS = {
    ">=": np.greater_equal,
    ">": np.greater,
    "<=": np.less_equal,
    "<": np.less,
    "==": np.equal,
    "!=": np.not_equal,
}
FINESTRES = ("1h", "6h", "24h")
COLUMNES_FILA = (
    "payment_format",
    "payment_currency",
    "amount_paid",
    "import_pagat_usd",
    "import_rebut_usd",
)
PERMESES = COLUMNES_FILA + tuple(columnes_variables(FINESTRES))
PROHIBIDES = ("y", "is_laundering", "id_intent", "tipologia", "id_transaccio", "timestamp")
FRACCIO_MAXIMA = 0.10  # una regla que s'activa en més del 10 % de les files no és una alerta
INTERVAL_CAPACITAT = (0.1, 50.0)  # avís si el motor binari surt d'aquest interval de la capacitat
MODES = ("totes", "alguna")


# Validació


def tipus_condicio(c: dict) -> list[str]:
    return [k for k in ("valor", "q", "en") if k in c]


def valida(especificacio) -> list[str]:
    """Llista de problemes (buida si l'especificació és correcta). No mira cap dada."""
    problemes: list[str] = []
    if not isinstance(especificacio, dict) or not especificacio.get("regles"):
        return ["falta la llista de regles"]
    ajustat = especificacio.get("estat") == "ajustat"
    if especificacio.get("estat") not in ("especificacio", "ajustat"):
        problemes.append("l'estat ha de ser especificacio o ajustat")
    ids = [r.get("id") for r in especificacio["regles"]]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
        problemes.append("identificadors de regla repetits o buits")
    for r in especificacio["regles"]:
        rid = r.get("id", "?")
        for k in ("nom", "senyal"):
            if not r.get(k):
                problemes.append(f"{rid}: falta {k}")
        pes = r.get("pes", 1)
        if not isinstance(pes, (int, float)) or isinstance(pes, bool) or pes <= 0:
            problemes.append(f"{rid}: el pes ha de ser positiu")
        modes = [m for m in MODES if m in r]
        if len(modes) != 1 or not isinstance(r[modes[0]], list) or not r[modes[0]]:
            problemes.append(f"{rid}: cal exactament una llista «totes» o «alguna» no buida")
            continue
        for c in r[modes[0]]:
            columna = c.get("columna")
            if columna in PROHIBIDES:
                problemes.append(f"{rid}: la columna {columna} no es pot fer servir")
            elif columna not in PERMESES:
                problemes.append(f"{rid}: la columna {columna} no és a la llista de permeses")
            tipus = tipus_condicio(c)
            if len(tipus) != 1 and not (tipus == ["valor", "q"] and ajustat):
                problemes.append(f"{rid}: la condició sobre {columna} ha de tenir valor, q o en")
                continue
            if "en" in c:
                if not isinstance(c["en"], list) or not c["en"] or "op" in c:
                    problemes.append(f"{rid}: la condició «en» de {columna} no és vàlida")
                continue
            if c.get("op") not in OPERADORS:
                problemes.append(f"{rid}: operador {c.get('op')} no vàlid")
            if "q" in c and not 0.0 < float(c["q"]) < 1.0:
                problemes.append(f"{rid}: q ha d'estar entre 0 i 1")
            if "mult" in c and not float(c["mult"]) > 0.0:
                problemes.append(f"{rid}: mult ha de ser positiu")
            if ajustat and "valor" not in c:
                problemes.append(f"{rid}: la condició sobre {columna} no té llindar ajustat")
    return problemes


def mode(regla: dict) -> str:
    return "totes" if "totes" in regla else "alguna"


def columnes_necessaries(especificacio: dict) -> list[str]:
    return sorted({c["columna"] for r in especificacio["regles"] for c in r[mode(r)]})


def identificadors(especificacio: dict) -> list[str]:
    return [r["id"] for r in especificacio["regles"]]


def pesos(especificacio: dict) -> np.ndarray:
    return np.array([float(r.get("pes", 1)) for r in especificacio["regles"]], dtype=np.float64)


# Signatura


def signatura(especificacio: dict) -> str:
    """SHA-256 del contingut (sense el camp signatura), independent de l'ordre de les claus."""
    cos = {k: v for k, v in especificacio.items() if k != "signatura"}
    text = json.dumps(cos, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def carrega(ruta: Optional[Path] = None, verifica: bool = True) -> dict:
    ruta = RUTA_REGLES if ruta is None else ruta
    especificacio = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    problemes = valida(especificacio)
    if problemes:
        raise SystemExit("Regles no vàlides: " + "; ".join(problemes))
    ajustat = especificacio.get("estat") == "ajustat"
    if verifica and ajustat and especificacio.get("signatura") != signatura(especificacio):
        raise SystemExit(f"{ruta.name} ha canviat després d'ajustar-lo (signatura diferent).")
    return especificacio


def desa(especificacio: dict, ruta: Optional[Path] = None) -> str:
    ruta = RUTA_REGLES if ruta is None else ruta
    sortida = copy.deepcopy(especificacio)
    sortida.pop("signatura", None)
    if sortida.get("estat") == "ajustat":
        sortida["signatura"] = signatura(sortida)
    text = yaml.safe_dump(sortida, sort_keys=False, allow_unicode=True, width=100)
    ruta.write_text(text, encoding="utf-8")
    return sortida.get("signatura", "")


def sense_ajust(especificacio: dict) -> dict:
    """Còpia en estat d'especificació: sense els llindars de q, el resum ni la signatura."""
    sortida = copy.deepcopy(especificacio)
    for clau in ("signatura", "resum_ajust"):
        sortida.pop(clau, None)
    for r in sortida["regles"]:
        for c in r[mode(r)]:
            if "q" in c:
                c.pop("valor", None)
    sortida["estat"] = "especificacio"
    return sortida


# Motor


def numerica(taula: pl.DataFrame, columna: str) -> np.ndarray:
    return taula[columna].cast(pl.Float64).to_numpy()


def activa_condicio(taula: pl.DataFrame, c: dict) -> np.ndarray:
    if "en" in c:
        return taula[c["columna"]].is_in(c["en"]).fill_null(False).to_numpy()
    x = numerica(taula, c["columna"])
    return (~np.isnan(x)) & OPERADORS[c["op"]](x, float(c["valor"]))


def activa(taula: pl.DataFrame, especificacio: dict) -> np.ndarray:
    """Matriu booleana (files per regles). Cap NaN no activa una condició numèrica."""
    if especificacio.get("estat") != "ajustat":
        raise ValueError("El motor no està ajustat.")
    columnes = []
    for r in especificacio["regles"]:
        parts = [activa_condicio(taula, c) for c in r[mode(r)]]
        if mode(r) == "totes":
            columnes.append(np.logical_and.reduce(parts))
        else:
            columnes.append(np.logical_or.reduce(parts))
    return np.column_stack(columnes)


def puntua(activacions: np.ndarray, especificacio: dict) -> np.ndarray:
    return activacions.astype(np.float64) @ pesos(especificacio)


# Ajust


def ajusta(especificacio: dict, taula: pl.DataFrame, dies: Optional[float] = None) -> dict:
    """Còpia ajustada. taula: només les files d'entrenament de F1 i les columnes necessàries.
    Cada condició amb q rep valor = max(minim, mult · quantil q), amb el mètode «higher» (sempre un
    valor observat)."""
    problemes = valida(especificacio)
    if problemes:
        raise ValueError("; ".join(problemes))
    sortida = copy.deepcopy(especificacio)
    sortida.pop("signatura", None)
    for r in sortida["regles"]:
        for c in r[mode(r)]:
            if "q" not in c:
                continue
            x = numerica(taula, c["columna"])
            x = x[np.isfinite(x)]
            if len(x) == 0:
                raise ValueError(f"{r['id']}: la columna {c['columna']} no té cap valor")
            valor = float(np.quantile(x, float(c["q"]), method="higher")) * float(
                c.get("mult", 1.0)
            )
            c["valor"] = max(valor, float(c["minim"])) if "minim" in c else valor
    sortida["estat"] = "ajustat"
    activacions = activa(taula, sortida)
    n = taula.height
    unio = activacions.any(axis=1)
    d = float(dies) if dies else float("nan")

    def resum(columna: np.ndarray) -> dict:
        return {
            "activacions": int(columna.sum()),
            "fraccio": float(columna.mean()),
            "per_dia": float(columna.sum() / d) if dies else float("nan"),
        }

    sortida["resum_ajust"] = {
        "files": int(n),
        "dies": d,
        "regles": {rid: resum(activacions[:, i]) for i, rid in enumerate(identificadors(sortida))},
        "unio": resum(unio),
    }
    return sortida


def problemes_ajust(especificacio: dict) -> tuple[list[str], list[str]]:
    """(errors, avisos) a partir del resum d'ajust desat (cobert per la signatura)."""
    resum = especificacio.get("resum_ajust")
    if especificacio.get("estat") != "ajustat" or not resum:
        return ["el motor no està ajustat"], []
    errors, avisos = [], []
    for rid, v in resum["regles"].items():
        if v["activacions"] == 0:
            errors.append(f"{rid}: no s'activa en cap fila de l'entrenament de F1")
        elif v["fraccio"] > FRACCIO_MAXIMA:
            errors.append(f"{rid}: s'activa en el {100 * v['fraccio']:.1f} % de les files")
    per_dia = resum["unio"]["per_dia"]
    baix, alt = (x * ALERTES_REFERENCIA for x in INTERVAL_CAPACITAT)
    if per_dia == per_dia and not baix <= per_dia <= alt:
        avisos.append(
            f"el motor binari genera {per_dia:.0f} alertes al dia, fora de [{baix:.0f}, {alt:.0f}]"
        )
    return errors, avisos


# Descripció


def taula_regles(activacions: np.ndarray, y, noms, dies: float) -> list[dict]:
    """Per regla i per al motor binari (alguna regla): activacions, per dia, precisió, recall i
    lift. Només descriu; cap decisió no en depèn."""
    y = np.asarray(y)
    positius, n = float(y.sum()), len(y)
    prevalenca = positius / n if n else float("nan")
    files = []
    columnes = [(rid, activacions[:, i]) for i, rid in enumerate(noms)]
    columnes.append(("alguna", activacions.any(axis=1)))
    for rid, f in columnes:
        k = int(f.sum())
        encerts = float(y[f].sum())
        precisio = encerts / k if k else float("nan")
        files.append(
            {
                "regla": rid,
                "activacions": k,
                "per_dia": k / dies,
                "precisio": precisio,
                "recall": encerts / positius if positius else float("nan"),
                "lift": precisio / prevalenca if k and prevalenca > 0 else float("nan"),
            }
        )
    return files
