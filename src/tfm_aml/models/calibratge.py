"""Bloc 5d: calibratge isotònic de l'E4 i d'e4_s6 i paritat amb el motor de servei (D14).

Dues preguntes:
  1. Ordenació. L'escala principal entrena l'XGBoost amb scale_pos_weight = negatius/positius
     (D11). La variant S6 repeteix l'E4 amb scale_pos_weight = 1 i la resta de D11 igual.
  2. Probabilitat. Una puntuació entrenada amb ponderació no és una probabilitat. Per a cada plec
     i llavor s'ajusta una regressió isotònica només amb la validació del mateix plec (Zadrozny i
     Elkan, 2002; Niculescu-Mizil i Caruana, 2005) i s'aplica a la prova. Les alertes es continuen
     triant amb la puntuació crua: la probabilitat calibrada només s'informa a l'analista, de
     manera que el calibratge no pot canviar cap resultat de l'escala.

El calibrador es desa com dues llistes (llindars i valors) i s'aplica amb una interpolació lineal:
la mateixa funció fora de línia i al motor de servei, sense dependre de scikit-learn en servei.

  bloc5 calibra              calibradors, taula, figura i regles A, B i C de D14
  bloc5 paritat-calibratge   probabilitats calibrades del motor de servei contra fora de línia
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

DECISIO = "D14"
MODELS = ("e4", "e4_s6")
LLAVORS = 5
GRUPS_ECE = 10
GRUPS_FIABILITAT = 20
RUTA_CALIBRATGE = RUTA_INFORMES / "calibratge"
ETIQUETES = {"e4": "E4 amb ponderació (D11)", "e4_s6": "E4 sense ponderació (S6)"}
CLASSES = ("crua", "calibrada")


# Calibrador


def ajusta_isotonica(s_validacio, y_validacio) -> dict:
    """Regressió isotònica de la puntuació de validació a l'etiqueta: {"x": [...], "y": [...]}."""
    from sklearn.isotonic import IsotonicRegression

    s = np.asarray(s_validacio, dtype=np.float64)
    y = np.asarray(y_validacio, dtype=np.float64)
    if y.min() == y.max():
        raise ValueError("La validació ha de tenir positius i negatius per calibrar.")
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(s, y)
    return {
        "x": iso.X_thresholds_.astype(float).tolist(),
        "y": iso.y_thresholds_.astype(float).tolist(),
    }


def aplica(calibrador: dict, s) -> np.ndarray:
    """Interpolació lineal entre llindars, retallada als extrems (igual que scikit-learn)."""
    x = np.asarray(calibrador["x"], dtype=np.float64)
    y = np.asarray(calibrador["y"], dtype=np.float64)
    return np.interp(np.asarray(s, dtype=np.float64), x, y)


def brier(p, y) -> float:
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def ece(p, y, grups: int = GRUPS_ECE) -> float:
    """Error de calibratge esperat amb grups de la mateixa mida (quantils de p)."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ordre = np.argsort(p, kind="stable")
    total = 0.0
    for index in np.array_split(ordre, int(grups)):
        if len(index):
            total += len(index) * abs(p[index].mean() - y[index].mean())
    return float(total / len(p))


def fiabilitat(p, y, grups: int = GRUPS_FIABILITAT):
    """(probabilitat mitjana, freqüència observada, mida) per grups de la mateixa mida."""
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ordre = np.argsort(p, kind="stable")
    files = [
        (float(p[i].mean()), float(y[i].mean()), int(len(i)))
        for i in np.array_split(ordre, int(grups))
        if len(i)
    ]
    return tuple(np.array([f[k] for f in files]) for k in range(3))


def resum(p, y) -> dict:
    p = np.asarray(p, dtype=np.float64)
    prevalenca = float(np.mean(y))
    return {
        "brier": brier(p, y),
        "ece": ece(p, y),
        "p_mitjana": float(p.mean()),
        "prevalenca": prevalenca,
        "quocient": float(p.mean() / prevalenca) if prevalenca > 0 else float("nan"),
    }


class Calibrat:
    """Un model amb predict_proba i el seu calibrador: el que fa servir el motor de servei."""

    def __init__(self, model, calibrador: dict):
        self.model, self.calibrador = model, calibrador

    def predict_proba(self, x):
        from tfm_aml.avaluacio.ablacio import puntua

        p = aplica(self.calibrador, puntua(self.model, x))
        return np.column_stack([1.0 - p, p])


def desa(calibrador: dict, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(calibrador), encoding="utf-8")


def carrega(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def assegura_d14() -> None:
    from tfm_aml.models import gbdt, variants
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, gbdt.signatura(variants.ESPECIFICACIO_D14))


# Calibratge del protocol


def calibra_plec(s_validacio, y_validacio, s_prova, y_prova, pi_ref):
    """Ajusta amb la validació i avalua a la prova: (calibrador, {crua, calibrada}, p_prova)."""
    from tfm_aml.avaluacio.metriques import Puntuacions

    calibrador = ajusta_isotonica(s_validacio, y_validacio)
    p_prova = aplica(calibrador, s_prova)
    resultat = {}
    for classe, q in (("crua", np.asarray(s_prova, dtype=np.float64)), ("calibrada", p_prova)):
        r = resum(q, y_prova)
        r["ap_std"] = Puntuacions(q, np.asarray(y_prova)).estadistics(pi_ref=pi_ref)["ap_std"]
        resultat[classe] = r
    return calibrador, resultat, p_prova


def calibra_tot(arrel: Path, claus, ctx, plecs, pi_ref, desa_a=None):
    """Calibra els dos models a totes les llavors i plecs. claus = (validació, prova) del npz."""
    files, corbes = [], {m: [] for m in MODELS}
    for model in MODELS:
        for llavor in range(LLAVORS):
            for plec in plecs:
                z = np.load(arrel / model / f"{plec.nom}_s{llavor}.npz")
                y_v, y_p = ctx.y[plec.validacio], ctx.y[plec.prova]
                s_v, s_p = z[claus[0]], z[claus[1]]
                if len(s_v) != len(y_v) or len(s_p) != len(y_p):
                    raise SystemExit(
                        f"{model} {plec.nom} llavor {llavor}: mida diferent del protocol."
                    )
                calibrador, resultat, p_prova = calibra_plec(s_v, y_v, s_p, y_p, pi_ref)
                if desa_a is not None:
                    desa(calibrador, desa_a / model / f"{plec.nom}_s{llavor}.json")
                for classe, r in resultat.items():
                    files.append(
                        {
                            "model": model,
                            "llavor": llavor,
                            "plec": plec.nom,
                            "classe": classe,
                            **r,
                            "n": int(len(y_p)),
                            "positius": int(y_p.sum()),
                        }
                    )
                if llavor == 0:
                    corbes[model].append((np.asarray(s_p, dtype=np.float64), p_prova, y_p))
    return pl.DataFrame(files), corbes


def familia(punts) -> dict:
    return {
        "mitjana": float(np.mean(punts)),
        "soroll": float(max(punts) - min(punts)),
        "punts": punts,
    }


def regles_d14(taula: pl.DataFrame) -> tuple[dict, list[str]]:
    """Regles A, B i C de D14 (fixades abans d'executar)."""
    resultats, linies = {}, []
    for model in MODELS:
        t = taula.filter(pl.col("model") == model)
        crua = t.filter(pl.col("classe") == "crua").sort(["llavor", "plec"])["brier"].to_numpy()
        calibrada = t.filter(pl.col("classe") == "calibrada").sort(["llavor", "plec"])["brier"]
        guanys = int((calibrada.to_numpy() < crua).sum())
        util = len(crua) == 15 and guanys >= 13
        resultats[f"D14 regla A: el calibratge és útil per a {model}"] = util
        linies.append(
            f"  regla A ({model}): el calibratge redueix el Brier a {guanys} de {len(crua)} "
            f"combinacions: {'sí' if util else 'no'}"
        )

    def per_llavor(model, classe, metrica):
        t = taula.filter((pl.col("model") == model) & (pl.col("classe") == classe))
        return [float(t.filter(pl.col("llavor") == s)[metrica].mean()) for s in range(LLAVORS)]

    ap = {m: familia(per_llavor(m, "crua", "ap_std")) for m in MODELS}
    for m in MODELS:
        punts = ", ".join(f"{x:.4f}" for x in ap[m]["punts"])
        linies.append(
            f"  AP estandarditzada {m}: mitjana {ap[m]['mitjana']:.4f}, soroll "
            f"{ap[m]['soroll']:.4f} ({punts})"
        )
    d = ap["e4_s6"]["mitjana"] - ap["e4"]["mitjana"]
    llindar = max(ap["e4_s6"]["soroll"], ap["e4"]["soroll"])
    resultats["D14 regla B: e4_s6 canvia el nivell de l'E4"] = abs(d) > llindar
    linies.append(
        f"  regla B (e4_s6 canvia el nivell de l'E4): diferència {d:+.4f}, soroll més gran "
        f"{llindar:.4f}: {'sí' if abs(d) > llindar else 'no'}"
    )
    br = {m: familia(per_llavor(m, "calibrada", "brier")) for m in MODELS}
    d = br["e4_s6"]["mitjana"] - br["e4"]["mitjana"]
    llindar = max(br["e4_s6"]["soroll"], br["e4"]["soroll"])
    veredicte = "equivalents" if abs(d) <= llindar else ("millor e4_s6" if d < 0 else "millor e4")
    resultats["D14 regla C: probabilitat final"] = veredicte
    for m in MODELS:
        linies.append(
            f"  Brier calibrat {m}: mitjana {br[m]['mitjana']:.7f}, soroll {br[m]['soroll']:.7f}"
        )
    linies.append(
        f"  regla C (probabilitat final): diferència {d:+.7f}, soroll més gran {llindar:.7f}: "
        f"{veredicte}"
    )
    for m in MODELS:
        for classe in CLASSES:
            t = taula.filter((pl.col("model") == m) & (pl.col("classe") == classe))
            linies.append(
                f"  descriptiu {m} {classe}: Brier {t['brier'].mean():.7f}, "
                f"ECE {t['ece'].mean():.7f}, quocient {t['quocient'].mean():.3f}, "
                f"AP estandarditzada {t['ap_std'].mean():.4f}"
            )
    return resultats, linies


def figura(corbes) -> None:
    from tfm_aml.memoria.estil import (
        GRIS,
        PALETA,
        aplica_estil,
        desa_figura,
        llegenda_dreta,
        plt,
    )

    aplica_estil()
    terra = 1e-6
    fig, eixos = plt.subplots(1, len(corbes), figsize=(9.5, 4.2), sharey=True)
    eixos = np.atleast_1d(eixos)
    for eix, (model, parts) in zip(eixos, corbes.items(), strict=True):
        s = np.concatenate([q[0] for q in parts])
        p = np.concatenate([q[1] for q in parts])
        y = np.concatenate([q[2] for q in parts])
        eix.plot(
            [terra, 1],
            [terra, 1],
            color=GRIS,
            linestyle=":",
            linewidth=1.2,
            label="Calibratge perfecte",
        )
        for q, color, etiqueta in (
            (s, PALETA[1], "Puntuació crua"),
            (p, PALETA[0], "Probabilitat calibrada"),
        ):
            mitjana, frequencia, _ = fiabilitat(q, y)
            eix.plot(
                np.maximum(mitjana, terra),
                np.maximum(frequencia, terra),
                color=color,
                linewidth=2,
                marker="o",
                markersize=4,
                label=etiqueta,
            )
        eix.set_xscale("log")
        eix.set_yscale("log")
        eix.set_xlim(terra, 1.2)
        eix.set_ylim(terra, 1.2)
        eix.set_title(ETIQUETES.get(model, model))
        eix.set_xlabel("Probabilitat predita (mitjana del grup)")
    eixos[0].set_ylabel("Freqüència observada de blanqueig")
    llegenda_dreta(eixos[-1])
    fig.tight_layout()
    desa_figura(fig, "fiabilitat", "calibratge")


def calibra(arguments: list[str]) -> int:
    """Tasca «bloc5 calibra»."""
    from tfm_aml.models.paritat import context_prova

    argparse.ArgumentParser(prog="bloc5 calibra").parse_args(arguments)
    assegura_d14()
    ctx, plecs, pi_ref = context_prova()
    arrel = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA
    falten = [
        f"{m}/{p.nom}_s{s}.npz"
        for m in MODELS
        for s in range(LLAVORS)
        for p in plecs
        if not (arrel / m / f"{p.nom}_s{s}.npz").exists()
    ]
    if falten:
        raise SystemExit(
            f"Falten puntuacions ({len(falten)}), per exemple {falten[:3]}: executa abans "
            "«bloc5 variant --model e4 --variant s6»."
        )
    carpeta = RUTA_CALIBRATGE / ETIQUETA
    taula, corbes = calibra_tot(arrel, ("validacio", "prova"), ctx, plecs, pi_ref, carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    taula.write_csv(carpeta / "calibratge_llarg.csv")
    _, linies = regles_d14(taula)
    (carpeta / "decisions_5d.txt").write_text("\n".join(linies) + "\n", encoding="utf-8")
    registre.info(
        f"Protocol {ETIQUETA}, pi_ref {pi_ref:.6f}, models {list(MODELS)}, {LLAVORS} llavors"
    )
    registre.info("Regles de D14:")
    for linia in linies:
        registre.info(linia)
    figura(corbes)
    registre.info(f"Escrit: {carpeta} (calibradors, taula i decisions) i la figura")
    return 0


# Paritat amb el motor de servei


class Joguina:
    """Model de joguina per a la paritat: el XGBoost petit de l'ablació i un calibrador isotònic
    ajustat amb el 30 % final del tram."""

    def __init__(self, y, llavor, arbres, dispositiu):
        from tfm_aml.avaluacio.ablacio import nou_model

        self.base = nou_model(y, llavor, arbres, dispositiu)
        self.calibrador = None

    def fit(self, x, y, verbose=False):
        from tfm_aml.avaluacio.ablacio import puntua

        k = int(len(y) * 0.7)
        self.base.fit(x[:k], y[:k], verbose=False)
        self.calibrador = ajusta_isotonica(puntua(self.base, x[k:]), y[k:])
        return self

    def predict_proba(self, x):
        return Calibrat(self.base, self.calibrador).predict_proba(x)


def paritat_calibratge(arguments: list[str]) -> int:
    """Tasca «bloc5 paritat-calibratge»."""
    from tfm_aml.eda.comu import carrega_taula
    from tfm_aml.variables import especificacio, matriu
    from tfm_aml.variables.flux import paritat_delta

    lector = argparse.ArgumentParser(prog="bloc5 paritat-calibratge")
    lector.add_argument("--hores-tram", type=float, default=24.0)
    lector.add_argument("--deltas", default="60,900")
    lector.add_argument("--arbres", type=int, default=30)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    assegura_d14()
    finestres = especificacio.finestres()
    deltas = [int(x) for x in opcions.deltas.split(",")]
    completa = (
        carrega_taula()
        .select(*matriu.COLUMNES_ENTRADA, pl.col("is_laundering").alias("y"))
        .sort("id_transaccio")
    )
    t0 = completa["timestamp"].min()
    tram = completa.filter(pl.col("timestamp") < t0 + timedelta(hours=opcions.hores_tram))
    etiquetes = tram["y"].to_numpy().astype(np.int8)
    taula = tram.select(matriu.COLUMNES_ENTRADA)
    registre.info(
        f"Tram: {taula.height} transaccions ({opcions.hores_tram:g} h), {int(etiquetes.sum())} "
        f"positius; delta {deltas}"
    )
    resultats, fallen = [], []
    for delta in deltas:
        r = paritat_delta(
            taula, etiquetes, finestres, delta, opcions.arbres, opcions.dispositiu, fabrica=Joguina
        )
        resultats.append(r)
        p = r["puntuacions"]
        registre.info(
            f"delta {delta} s: variables "
            f"{'idèntiques' if r['variables']['exactes'] else 'properes'} "
            f"(diferència màxima {r['variables']['diferencia_maxima']:.2e}); probabilitat "
            "calibrada: "
            + ("sense model" if p is None else f"diferència màxima {p['diferencia_maxima']:.2e}")
        )
        if not r["correcta"] or p is None:
            fallen.append(delta)
    ruta = RUTA_CALIBRATGE / "paritat.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(
            {"hores_tram": opcions.hores_tram, "resultats": resultats}, indent=2, default=str
        ),
        encoding="utf-8",
    )
    if fallen:
        registre.info(f"PARITAT DEL CALIBRATGE: FALLA per a delta {fallen}")
        return 1
    registre.info(
        "PARITAT DEL CALIBRATGE: correcta (el motor de servei dona les mateixes probabilitats "
        "calibrades)"
    )
    return 0
