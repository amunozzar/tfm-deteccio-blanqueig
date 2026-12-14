"""Bloc 5e: explicabilitat de l'E4 sense ponderació (e4_s6) i de l'E4 amb TreeSHAP. Descriptiu.

Els models no es desen: es reconstrueixen amb els hiperparàmetres, la llavor, la parada anticipada i
el scale_pos_weight de l'execució original, i les puntuacions reconstruïdes de la prova han de
coincidir amb les desades (si no, s'atura sense explicar res). Les contribucions SHAP les calcula
el mateix XGBoost (pred_contribs, TreeSHAP exacte; Lundberg et al., 2020) a l'escala del logit, i
la seva suma més el terme constant ha de donar el marge del model.

  bloc5 explica            models nous (GPU): taules a reports/explicabilitat/protocol-v1 i figures
  bloc5 explica --antic    models antics (CPU) reconstruïts amb el codi nou: taules a
                           reports/explicabilitat/antic, per comprovar la paritat amb «paritat-5e»

Tres subconjunts de cada plec de prova: una mostra uniforme de 20000 transaccions (llavor 2024),
els positius i les alertes (puntuació per sobre del llindar de validació de 240 alertes al dia).
Les variables s'agrupen en cinc famílies: el grup 1, les finestres del grup 2, l'historial
il·limitat del grup 2 (S5 de D13), l'historial del parell (S4 de D13) i la resta del grup 3.
"""

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

MODELS = ("e4_s6", "e4")
ETIQUETES = {"e4_s6": "E4 sense ponderació (S6)", "e4": "E4 amb ponderació (D11)"}
MOSTRA = 20_000
LLAVOR_MOSTRA = 2024
SUBCONJUNTS = ("mostra", "positius", "alertes")
FAMILIES = ("G1 transacció", "G2 finestres", "G2 historial", "G3 parell", "G3 estructura")
DEPENDENCIA = ("g3_parella_n", "g3_parella_recencia")
PRINCIPALS = 8
TOLERANCIA_PUNTUACIO = 1e-6
TOLERANCIA_ADDITIVA = 1e-3
RUTA_EXPLICABILITAT = RUTA_INFORMES / "explicabilitat"
SENSE_TIPOLOGIA = {"sense tipologia", "sense_tipologia", None}


def families(noms) -> dict:
    from tfm_aml.models import gbdt, variants

    grups = gbdt.columnes_grups()
    sortida = {}
    for c in noms:
        if c in grups["grup1"]:
            sortida[c] = FAMILIES[0]
        elif c in variants.HISTORIAL_GRUP2:
            sortida[c] = FAMILIES[2]
        elif c in grups["grup2"]:
            sortida[c] = FAMILIES[1]
        elif c in variants.HISTORIAL_PARELLA:
            sortida[c] = FAMILIES[3]
        elif c in grups["grup3"]:
            sortida[c] = FAMILIES[4]
        else:
            raise ValueError(f"Variable sense família: {c}")
    return sortida


# D'on surten els models: execució nova o antiga


@dataclass
class Font:
    """Fitxers i noms de camps d'una execució (nova o antiga) del protocol."""

    nom: str
    informes: Path
    puntuacions: Path
    calibratge: Path
    clau_prova: str
    camps: dict
    sortida: Path

    def info(self, model: str, plec: str) -> dict:
        d = json.loads((self.informes / model / f"{plec}_s0.json").read_text(encoding="utf-8"))
        c = self.camps
        llindars = d[c["llindars"]]
        k240 = llindars.get("k240")
        return {
            "parametres": d[c["parametres"]],
            "arbres": int(d[c["arbres"]]),
            "rondes_parada": d.get(c["rondes_parada"]),
            "scale_pos_weight": d.get("scale_pos_weight"),
            "k240": float("inf") if k240 is None else float(k240),
        }

    def prova(self, model: str, plec: str) -> np.ndarray:
        return np.load(self.puntuacions / model / f"{plec}_s0.npz")[self.clau_prova]

    def calibrador(self, model: str, plec: str) -> Optional[dict]:
        ruta = self.calibratge / model / f"{plec}_s0.json"
        return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def font_nova() -> Font:
    from tfm_aml.models.calibratge import RUTA_CALIBRATGE

    return Font(
        "nova",
        RUTA_INFORMES_PROTOCOL / ETIQUETA,
        RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA,
        RUTA_CALIBRATGE / ETIQUETA,
        "prova",
        {
            "parametres": "parametres",
            "arbres": "n_arbres",
            "rondes_parada": "rondes_parada",
            "llindars": "llindars",
        },
        RUTA_EXPLICABILITAT / ETIQUETA,
    )


def font_antiga(antic: Path) -> Font:
    return Font(
        "antiga",
        antic / "reports" / "protocol" / ETIQUETA,
        antic / "data" / "processed" / "protocol" / ETIQUETA,
        antic / "reports" / "calibration" / ETIQUETA,
        "te",
        {
            "parametres": "params",
            "arbres": "n_trees",
            "rondes_parada": "early_stopping_rounds",
            "llindars": "thresholds",
        },
        RUTA_EXPLICABILITAT / "antic",
    )


# Càlcul


def reconstrueix(info: dict, s_desada, x, y, plec, dispositiu: str):
    """Booster del plec amb la llavor 0 i comprovació que dona les puntuacions desades.

    A l'escala, el model de la llavor 0 surt de l'estudi d'Optuna, que el retorna carregat des dels
    seus bytes (gbdt.ajusta), i les puntuacions desades es van calcular amb aquest model carregat.
    Un booster carregat des de bytes no conserva el dispositiu d'entrenament i puntua amb el
    predictor de la CPU, mentre que el booster en memòria entrenat a la GPU puntua a la GPU: tots
    dos sumen les fulles en un ordre diferent (diferències de l'ordre de 1e-6). Per reproduir
    exactament les puntuacions desades, aquí es fa el mateix pas pels bytes. Retorna també la
    diferència del booster en memòria, com a diagnòstic."""
    from tfm_aml.models import gbdt

    r = gbdt.reajusta(
        x[plec.entrenament],
        y[plec.entrenament],
        x[plec.validacio],
        y[plec.validacio],
        info["parametres"],
        0,
        dispositiu=dispositiu,
        rondes_parada=info["rondes_parada"],
        scale_pos_weight=info["scale_pos_weight"],
    )
    s_memoria = gbdt.puntua(r["model"], x[plec.prova], r["arbres"]).astype(np.float32)
    model = gbdt.de_bytes(r["dades"])
    s = gbdt.puntua(model, x[plec.prova], r["arbres"]).astype(np.float32)
    diferencia = float(np.max(np.abs(s - s_desada))) if len(s) else 0.0
    diferencia_memoria = float(np.max(np.abs(s_memoria - s_desada))) if len(s) else 0.0
    if r["arbres"] != info["arbres"] or diferencia > TOLERANCIA_PUNTUACIO:
        raise SystemExit(
            f"{plec.nom}: el model reconstruït no és l'avaluat (arbres {r['arbres']} contra "
            f"{info['arbres']}, diferència màxima de puntuació {diferencia:.2e}; amb el booster en "
            f"memòria, {diferencia_memoria:.2e}). No s'explica res."
        )
    return model, r["arbres"], diferencia, diferencia_memoria


def contribucions(model, x, arbres: int):
    """(contribucions per variable, terme constant) a l'escala del logit."""
    import xgboost as xgb

    c = model.predict(xgb.DMatrix(x), pred_contribs=True, iteration_range=(0, int(arbres)))
    return c[:, :-1].astype(np.float64), c[:, -1].astype(np.float64)


def marges(model, x, arbres: int) -> np.ndarray:
    import xgboost as xgb

    m = model.predict(xgb.DMatrix(x), output_margin=True, iteration_range=(0, int(arbres)))
    return m.astype(np.float64)


def subconjunts(s_prova, y_prova, k240: float) -> dict:
    """Índexs (dins de la prova del plec) de la mostra, dels positius i de les alertes."""
    rng = np.random.default_rng(LLAVOR_MOSTRA)
    n = len(y_prova)
    mostra = np.sort(rng.choice(n, size=min(MOSTRA, n), replace=False))
    return {
        "mostra": mostra,
        "positius": np.flatnonzero(y_prova == 1),
        "alertes": np.flatnonzero(s_prova >= k240),
    }


def tria_exemples(s_prova, y_prova, tipologia, noms_tipologies, alertes) -> list:
    """El positiu alertat amb més puntuació de fins a tres tipologies, la falsa alarma amb més
    puntuació i el positiu no alertat de puntuació mediana: [(nom, índex dins de la prova)]."""
    sortida = []
    alertat = np.zeros(len(y_prova), dtype=bool)
    alertat[alertes] = True
    encerts = np.flatnonzero(alertat & (y_prova == 1))
    vistes = set()
    for i in encerts[np.argsort(-s_prova[encerts], kind="stable")]:
        t = int(tipologia[i])
        nom = noms_tipologies[t] if 0 <= t < len(noms_tipologies) else None
        if nom in SENSE_TIPOLOGIA or nom in vistes:
            continue
        vistes.add(nom)
        sortida.append((f"encert {nom}", int(i)))
        if len(vistes) == 3:
            break
    falses = np.flatnonzero(alertat & (y_prova == 0))
    if len(falses):
        sortida.append(("falsa alarma", int(falses[np.argmax(s_prova[falses])])))
    perduts = np.flatnonzero(~alertat & (y_prova == 1))
    if len(perduts):
        ordre = perduts[np.argsort(s_prova[perduts], kind="stable")]
        sortida.append(("positiu no alertat", int(ordre[len(ordre) // 2])))
    return sortida


def estabilitat(files: list, models, plecs) -> dict:
    """Correlació de Spearman de la importància (mostra) entre parells de plecs, per model. Els
    empats (per exemple, variables sense cap pes) reben el rang mitjà, de manera que el resultat
    no depèn de l'ordre alfabètic dels noms de les variables."""
    from scipy.stats import rankdata

    sortida = {}
    for m in models:
        vectors = {}
        for p in plecs:
            r = sorted(
                (
                    f
                    for f in files
                    if f["model"] == m and f["plec"] == p and f["subconjunt"] == "mostra"
                ),
                key=lambda f: f["variable"],
            )
            vectors[p] = np.array([f["mitjana_abs"] for f in r])
        parells = {}
        for i, a in enumerate(plecs):
            for b in plecs[i + 1 :]:
                if len(vectors[a]) and len(vectors[b]):
                    ra, rb = rankdata(vectors[a]), rankdata(vectors[b])
                    parells[f"{a}-{b}"] = float(np.corrcoef(ra, rb)[0, 1])
        sortida[m] = parells
    return sortida


def mitjana_plecs(files, model, subconjunt, clau="mitjana_abs", per="variable") -> dict:
    valors = {}
    for f in files:
        if f["model"] == model and f["subconjunt"] == subconjunt:
            valors.setdefault(f[per], []).append(f[clau])
    return {k: float(np.mean(v)) for k, v in valors.items()}


def explica(font: Font, models, plecs, ctx, x, noms, dispositiu: str) -> dict:
    """Taules d'importància, famílies i exemples i les dades de les figures."""
    from tfm_aml.models.calibratge import aplica

    familia = families(noms)
    importancia, quotes, exemples = [], [], []
    resum = {"font": font.nom, "models": list(models), "llavor": 0, "comprovacions": []}
    dependencia = {}
    for m in models:
        for plec in plecs:
            info = font.info(m, plec.nom)
            s_prova = font.prova(m, plec.nom).astype(np.float64)
            model, arbres, diferencia, diferencia_memoria = reconstrueix(
                info, font.prova(m, plec.nom), x, ctx.y, plec, dispositiu
            )
            y_prova = ctx.y[plec.prova]
            sub = subconjunts(s_prova, y_prova, info["k240"])
            index = np.unique(np.concatenate(list(sub.values())))
            xe = x[plec.prova[index]]
            phi, base = contribucions(model, xe, arbres)
            error = float(np.max(np.abs(phi.sum(1) + base - marges(model, xe, arbres))))
            resum["comprovacions"].append(
                {
                    "model": m,
                    "plec": plec.nom,
                    "arbres": arbres,
                    "diferencia_puntuacio": diferencia,
                    "diferencia_memoria": diferencia_memoria,
                    "error_additiu": error,
                    "explicades": int(len(index)),
                    "alertes": int(len(sub["alertes"])),
                    "positius": int(len(sub["positius"])),
                }
            )
            if error > TOLERANCIA_ADDITIVA:
                raise SystemExit(
                    f"{m} {plec.nom}: les contribucions no sumen el marge ({error:.2e})."
                )
            posicio = {r: k for k, r in enumerate(index)}
            for nom_sub, files in sub.items():
                if not len(files):
                    continue
                p = phi[[posicio[r] for r in files]]
                absoluta, amb_signe = np.abs(p).mean(0), p.mean(0)
                for j, c in enumerate(noms):
                    importancia.append(
                        {
                            "model": m,
                            "plec": plec.nom,
                            "subconjunt": nom_sub,
                            "variable": c,
                            "familia": familia[c],
                            "mitjana_abs": float(absoluta[j]),
                            "mitjana": float(amb_signe[j]),
                        }
                    )
                total = float(absoluta.sum())
                for f in FAMILIES:
                    v = float(sum(absoluta[j] for j, c in enumerate(noms) if familia[c] == f))
                    quotes.append(
                        {
                            "model": m,
                            "plec": plec.nom,
                            "subconjunt": nom_sub,
                            "familia": f,
                            "mitjana_abs": v,
                            "quota": v / total if total > 0 else float("nan"),
                        }
                    )
            if m == models[0]:
                files = sub["mostra"]
                dependencia[plec.nom] = {
                    c: (
                        x[plec.prova[files], noms.index(c)].astype(np.float64),
                        phi[[posicio[r] for r in files], noms.index(c)],
                    )
                    for c in DEPENDENCIA
                }
            if m == models[0] and plec is plecs[-1]:
                calibrador = font.calibrador(m, plec.nom)
                tipologia = ctx.tipologia[plec.prova]
                for nom_ex, i in tria_exemples(
                    s_prova, y_prova, tipologia, ctx.noms_tipologies, sub["alertes"]
                ):
                    ph = phi[posicio[i]]
                    ordre = np.argsort(-np.abs(ph))
                    fila = plec.prova[i]
                    exemples.append(
                        {
                            "model": m,
                            "plec": plec.nom,
                            "exemple": nom_ex,
                            "fila": int(fila),
                            "etiqueta": int(y_prova[i]),
                            "puntuacio": float(s_prova[i]),
                            "probabilitat": float(aplica(calibrador, [s_prova[i]])[0])
                            if calibrador
                            else float("nan"),
                            "base": float(base[0]),
                            "principals": [
                                (noms[j], float(x[fila, j]), float(ph[j]))
                                for j in ordre[:PRINCIPALS]
                            ],
                            "resta": float(ph[ordre[PRINCIPALS:]].sum()),
                        }
                    )
            registre.info(
                f"{m} {plec.nom}: {arbres} arbres, diferència de puntuació {diferencia:.1e} (en "
                f"memòria {diferencia_memoria:.1e}), error "
                f"additiu {error:.1e}, {len(index)} transaccions explicades, "
                f"{len(sub['alertes'])} alertes, {len(sub['positius'])} positius"
            )
            del model
            gc.collect()
    resum["estabilitat"] = estabilitat(importancia, models, [p.nom for p in plecs])
    return {
        "importancia": importancia,
        "families": quotes,
        "exemples": exemples,
        "resum": resum,
        "dependencia": dependencia,
    }


def desa(resultat: dict, carpeta: Path) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(resultat["importancia"]).write_csv(carpeta / "importancia_llarga.csv")
    pl.DataFrame(resultat["families"]).write_csv(carpeta / "families.csv")
    exemples = [{**e, "principals": json.dumps(e["principals"])} for e in resultat["exemples"]]
    pl.DataFrame(exemples).write_csv(carpeta / "exemples.csv")
    (carpeta / "resum.json").write_text(
        json.dumps(resultat["resum"], indent=2) + "\n", encoding="utf-8"
    )


def mostra_resum(resultat: dict, models) -> None:
    files, quotes = resultat["importancia"], resultat["families"]
    for m in models:
        g = mitjana_plecs(files, m, "mostra")
        registre.info(f"{m}: deu variables amb més pes (mitjana del valor absolut, mostra, plecs)")
        for c, v in sorted(g.items(), key=lambda kv: -kv[1])[:10]:
            registre.info(f"  {c:28s} {v:.4f}")
        for s in SUBCONJUNTS:
            q = mitjana_plecs(quotes, m, s, clau="quota", per="familia")
            registre.info(
                f"  famílies ({s}): "
                + "; ".join(f"{f} {q.get(f, float('nan')):.2f}" for f in FAMILIES)
            )
        e = resultat["resum"]["estabilitat"].get(m, {})
        registre.info(
            "  estabilitat entre plecs (Spearman): "
            + ", ".join(f"{k} {v:.3f}" for k, v in e.items())
        )


# Figures


def figures(resultat: dict, models) -> list:
    from matplotlib.patches import Patch

    from tfm_aml.memoria.estil import (
        GRIS,
        PALETA,
        aplica_estil,
        desa_figura,
        llegenda_dreta,
        llegenda_figura,
        plt,
    )

    aplica_estil()
    fetes = []
    files, quotes = resultat["importancia"], resultat["families"]
    maneigs = [Patch(color=PALETA[j]) for j in range(len(models))]
    etiquetes = [ETIQUETES.get(m, m) for m in models]
    alt = 0.8 / len(models)

    g = {m: mitjana_plecs(files, m, "mostra") for m in models}
    principals = sorted(g[models[0]], key=lambda c: -g[models[0]][c])[:15][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    for j, m in enumerate(models):
        ys = np.arange(len(principals)) + (len(models) - 1) / 2 * alt - j * alt
        ax.barh(
            ys,
            [g[m].get(c, 0.0) for c in principals],
            alt,
            color=PALETA[j],
            edgecolor="white",
            linewidth=1,
            label=ETIQUETES.get(m, m),
        )
    ax.set_yticks(np.arange(len(principals)))
    ax.set_yticklabels(principals)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mitjana del valor absolut de SHAP (logit), mostra de la prova, tres plecs")
    ax.set_title("Variables amb més pes")
    llegenda_dreta(ax)
    fetes += desa_figura(fig, "importancia_global", "explicabilitat")

    fig, eixos = plt.subplots(1, len(SUBCONJUNTS), figsize=(10.5, 3.4), sharey=True)
    for ax, s in zip(eixos, SUBCONJUNTS, strict=True):
        for j, m in enumerate(models):
            q = mitjana_plecs(quotes, m, s, clau="quota", per="familia")
            ys = np.arange(len(FAMILIES))[::-1] + (len(models) - 1) / 2 * alt - j * alt
            ax.barh(ys, [q.get(f, 0.0) for f in FAMILIES], alt, color=PALETA[j], edgecolor="white")
        ax.set_yticks(np.arange(len(FAMILIES))[::-1])
        ax.set_yticklabels(FAMILIES)
        ax.set_title(s.capitalize())
        ax.set_xlim(0, 1)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Quota del pes total")
    fig.tight_layout()
    llegenda_figura(fig, maneigs, etiquetes)
    fetes += desa_figura(fig, "families", "explicabilitat")

    if resultat["dependencia"]:
        fig, eixos = plt.subplots(1, len(DEPENDENCIA), figsize=(9.5, 3.6))
        for ax, c in zip(eixos, DEPENDENCIA, strict=True):
            xs = np.concatenate([d[c][0] for d in resultat["dependencia"].values()])
            ph = np.concatenate([d[c][1] for d in resultat["dependencia"].values()])
            ax.scatter(xs, ph, s=3, color=PALETA[0], alpha=0.25, linewidths=0)
            ax.axhline(0, color=GRIS, linewidth=1)
            ax.set_xscale("symlog")
            ax.set_xlabel(f"{c} (escala logarítmica simètrica)")
            ax.set_title(c)
        eixos[0].set_ylabel(f"SHAP de la variable, {ETIQUETES.get(models[0], models[0])}")
        fig.tight_layout()
        fetes += desa_figura(fig, "dependencia_parella", "explicabilitat")

    exemples = resultat["exemples"]
    if exemples:
        fig, eixos = plt.subplots(len(exemples), 1, figsize=(7.5, 2.1 * len(exemples)))
        eixos = np.atleast_1d(eixos)
        for ax, e in zip(eixos, exemples, strict=True):
            items = e["principals"][::-1]
            valors = [v for _, _, v in items]
            ax.barh(
                range(len(items)),
                valors,
                color=[PALETA[1] if v > 0 else PALETA[0] for v in valors],
                edgecolor="white",
            )
            ax.axvline(0, color=GRIS, linewidth=1)
            ax.set_yticks(range(len(items)))
            ax.set_yticklabels([f"{c} = {v:.3g}" for c, v, _ in items])
            ax.grid(axis="x")
            ax.grid(axis="y", visible=False)
            prob = "" if np.isnan(e["probabilitat"]) else f", probabilitat {e['probabilitat']:.3f}"
            ax.set_title(
                f"{e['exemple']} (etiqueta {e['etiqueta']}, puntuació {e['puntuacio']:.3f}{prob})"
            )
        eixos[-1].set_xlabel("Contribució SHAP al logit")
        fig.tight_layout()
        llegenda_figura(
            fig,
            [Patch(color=PALETA[1]), Patch(color=PALETA[0])],
            ["Cap a alerta", "En contra de l'alerta"],
        )
        fetes += desa_figura(fig, "exemples_locals", "explicabilitat")
    return fetes


# Tasca


def explica_tasca(arguments: list[str]) -> int:
    """Tasca «bloc5 explica»."""
    from tfm_aml.configuracio import ruta_antic
    from tfm_aml.models import gbdt
    from tfm_aml.models.escala import carrega_matriu
    from tfm_aml.models.paritat import context_prova

    lector = argparse.ArgumentParser(prog="bloc5 explica")
    lector.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    lector.add_argument("--antic", action="store_true", help="models antics reconstruïts a la CPU")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    font = font_antiga(ruta_antic()) if opcions.antic else font_nova()
    dispositiu = "cpu" if opcions.antic else opcions.dispositiu
    ctx, plecs, _ = context_prova()
    noms = gbdt.columnes("e4")
    x = carrega_matriu(noms, ctx)
    registre.info(
        f"Explicabilitat ({font.nom}): models {opcions.models}, plecs {[p.nom for p in plecs]}, "
        f"{len(noms)} variables, {dispositiu}, mostra de {MOSTRA} (llavor {LLAVOR_MOSTRA})"
    )
    resultat = explica(font, opcions.models, plecs, ctx, x, noms, dispositiu)
    desa(resultat, font.sortida)
    mostra_resum(resultat, opcions.models)
    if not opcions.antic:
        figures(resultat, opcions.models)
        registre.info("Figures: reports/figures/explicabilitat")
    registre.info(f"Escrit: {font.sortida}")
    return 0
