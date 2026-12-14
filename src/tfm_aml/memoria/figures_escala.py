"""Bloc 5e: figures de l'escala per a la memòria a partir dels informes del protocol. No entrena.

  bloc5 figures         figures de resum (llegeix els resultats_llargs*.csv del protocol)
  bloc5 figures --pr    a més, corbes precisió-recall d'un plec (carrega les dades)

Escriu reports/figures/escala/*.pdf i *.png i reports/figures/escala/xifres.txt, amb les xifres de
cada figura en text com a taula de comprovació. Les llegendes van sempre fora de l'àrea de dades.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

registre = missatges.obte(__name__)

CARPETA = "escala"
ESGLAONS = [
    ("e0", "E0 regles"),
    ("e1", "E1 logística"),
    ("e2", "E2 G1"),
    ("e3", "E3 G1+G2"),
    ("e4", "E4 G1+G2+G3"),
]
VARIANTS = [
    ("e3", "E3", "principal"),
    ("e3_s1", "E3 S1", "D12"),
    ("e3_s2", "E3 S2", "D12"),
    ("e3_s3", "E3 S3", "D12"),
    ("e4", "E4", "principal"),
    ("e4_s1", "E4 S1", "D12"),
    ("e4_s2", "E4 S2", "D12"),
    ("e4_s3", "E4 S3", "D12"),
    ("e4_s4", "E4 S4", "D13"),
    ("e4_s5", "E4 S5", "D13"),
    ("e4_s6", "E4 S6", "D14"),
]
GRUPS_VARIANTS = {
    "principal": "Model principal",
    "D12": "Sensibilitat D12",
    "D13": "Descomposició D13",
    "D14": "Sense ponderació D14",
}
PLECS = ["F1", "F2", "F3"]
PRESSUPOSTOS = [240, 500, 1000, 2000]
PI_REF = 0.001092


def carrega_resultats(carpeta: Path) -> dict:
    """{(model amb llavor, plec, mètrica): (punt, inferior, superior)} de tots els
    resultats_llargs*.csv. El primer que apareix mana: els informes comparteixen puntuacions i
    llavor del bootstrap, de manera que un model repetit dona les mateixes xifres."""
    sortida = {}
    for ruta in sorted(carpeta.glob("resultats_llargs*.csv")):
        for r in pl.read_csv(ruta).iter_rows(named=True):
            clau = (r["model"], r["plec"], r["metrica"])
            sortida.setdefault(clau, (float(r["punt"]), float(r["inferior"]), float(r["superior"])))
    return sortida


def llavors(res, model, plec="mitjana", metrica="ap_std") -> list:
    valors = []
    for s in range(20):
        v = res.get((f"{model}:{s}", plec, metrica))
        if v is not None:
            valors.append(v[0])
    return valors


def familia(res, model, plec="mitjana", metrica="ap_std"):
    v = llavors(res, model, plec, metrica)
    if not v:
        return None
    return {"mitjana": float(np.mean(v)), "min": min(v), "max": max(v), "n": len(v), "punts": v}


def figura_escala(res, plt, linies, estil):
    families = [(et, familia(res, m), familia(res, m, metrica="precisio240")) for m, et in ESGLAONS]
    families = [f for f in families if f[1] is not None]
    if not families:
        return []
    fig, eixos = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, k, titol in (
        (eixos[0], 1, "AP estandarditzada"),
        (eixos[1], 2, "Precisió a 240 alertes al dia"),
    ):
        for i, f in enumerate(families):
            d = f[k]
            if d is None:
                continue
            ax.bar(i, d["mitjana"], 0.6, color=estil.PALETA[0], edgecolor="white", linewidth=2)
            ax.vlines(i, d["min"], d["max"], color=estil.TEXT, linewidth=1.5)
            despl = np.linspace(-0.12, 0.12, d["n"]) if d["n"] > 1 else np.zeros(1)
            ax.scatter(i + despl, d["punts"], s=12, color=estil.TEXT, zorder=3)
            ax.annotate(
                f"{d['mitjana']:.3f}",
                (i, d["max"]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
        if k == 1:
            ax.axhline(PI_REF, color=estil.GRIS, linestyle=":", linewidth=1.2)
        ax.set_xticks(np.arange(len(families)))
        ax.set_xticklabels([f[0].replace(" ", "\n", 1) for f in families])
        ax.set_title(titol)
        ax.set_ylim(0, max([f[k]["max"] for f in families if f[k] is not None] + [0.01]) * 1.18)
    fig.tight_layout()
    linies.append("escala (mitjana, mínim, màxim, llavors)")
    for et, a, p in families:
        prec = (
            "precisió a 240 no disponible"
            if p is None
            else f"precisió a 240 {p['mitjana']:.4f} [{p['min']:.4f}, {p['max']:.4f}]"
        )
        linies.append(
            f"  {et}: AP {a['mitjana']:.4f} [{a['min']:.4f}, {a['max']:.4f}] n={a['n']}; {prec}"
        )
    return estil.desa_figura(fig, "escala", CARPETA)


def figura_plecs(res, plt, linies, estil):
    models = [(m, et) for m, et in ESGLAONS[2:] if familia(res, m) is not None]
    if not models:
        return []
    fig, ax = plt.subplots(figsize=(8, 3.9))
    w = 0.22
    linies.append("ap_per_plec (mitjana i rang entre llavors)")
    for j, (m, et) in enumerate(models):
        for i, p in enumerate(PLECS):
            d = familia(res, m, p)
            if d is None:
                continue
            x = i + (j - (len(models) - 1) / 2) * w
            ax.vlines(x, d["min"], d["max"], color=estil.PALETA[j], linewidth=2)
            ax.scatter(
                np.full(d["n"], x),
                d["punts"],
                s=14,
                color=estil.PALETA[j],
                edgecolor="white",
                zorder=3,
            )
            ax.hlines(
                d["mitjana"], x - w * 0.35, x + w * 0.35, color=estil.TEXT, linewidth=1.5, zorder=4
            )
            linies.append(
                f"  {et} {p}: {d['mitjana']:.4f} [{d['min']:.4f}, {d['max']:.4f}] "
                f"rang {d['max'] - d['min']:.4f}"
            )
        ax.scatter([], [], s=30, color=estil.PALETA[j], label=et)
    ax.set_xticks(range(len(PLECS)))
    ax.set_xticklabels(PLECS)
    ax.set_ylabel("AP estandarditzada")
    ax.set_title("AP per plec i llavor (marca negra: mitjana)")
    estil.llegenda_dreta(ax)
    return estil.desa_figura(fig, "ap_per_plec", CARPETA)


def figura_variants(res, plt, linies, estil):
    files = [(m, et, g, familia(res, m)) for m, et, g in VARIANTS]
    files = [f for f in files if f[3] is not None]
    if not files:
        return []
    colors = {g: estil.PALETA[i] for i, g in enumerate(GRUPS_VARIANTS)}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(files) + 1.4))
    ys = np.arange(len(files))[::-1]
    for y, (_m, _et, g, d) in zip(ys, files, strict=True):
        ax.hlines(y, d["min"], d["max"], color=colors[g], linewidth=2.5)
        ax.scatter(
            d["punts"], np.full(d["n"], y), s=14, color=colors[g], edgecolor="white", zorder=3
        )
        ax.vlines(d["mitjana"], y - 0.25, y + 0.25, color=estil.TEXT, linewidth=2, zorder=4)
        ax.annotate(
            f"{d['mitjana']:.3f}",
            (d["max"], y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )
    for m in ("e3", "e4"):
        d = familia(res, m)
        if d is not None:
            ax.axvline(d["mitjana"], color=estil.GRIS, linestyle="--", linewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f[1] for f in files])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AP estandarditzada (mitjana dels tres plecs)")
    ax.set_title("Sensibilitats D12, descomposició D13 i ponderació D14")
    presents = {f[2] for f in files}
    for g, et in GRUPS_VARIANTS.items():
        if g in presents:
            ax.scatter([], [], s=30, color=colors[g], label=et)
    estil.llegenda_dreta(ax)
    linies.append("variants (mitjana, mínim, màxim)")
    for _m, et, g, d in files:
        linies.append(
            f"  {et} ({g}): {d['mitjana']:.4f} [{d['min']:.4f}, {d['max']:.4f}] "
            f"soroll {d['max'] - d['min']:.4f}"
        )
    return estil.desa_figura(fig, "variants", CARPETA)


def figura_pressupost(res, plt, linies, estil):
    series = []
    for m, et in ESGLAONS:
        valors = [familia(res, m, metrica=f"recall{b}") for b in PRESSUPOSTOS]
        if all(v is not None for v in valors):
            series.append((m, et, valors))
    if not series:
        return []
    fig, ax = plt.subplots(figsize=(8, 4.1))
    xs = np.arange(len(PRESSUPOSTOS))
    linies.append("recall_pressupost (mitjana entre llavors)")
    j = 0
    for m, et, valors in series:
        mu = np.array([v["mitjana"] for v in valors])
        lo = np.array([v["min"] for v in valors])
        hi = np.array([v["max"] for v in valors])
        if m == "e0":
            color, estil_linia = estil.GRIS, ":"
        else:
            color, estil_linia = estil.PALETA[j], "-"
            j += 1
        ax.plot(
            xs,
            mu,
            color=color,
            linewidth=2,
            linestyle=estil_linia,
            marker="o",
            markersize=4,
            label=et,
        )
        if (hi - lo).max() > 0:
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
        linies.append(
            f"  {et}: "
            + "  ".join(
                f"{b}:{v['mitjana']:.4f}" for b, v in zip(PRESSUPOSTOS, valors, strict=True)
            )
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([str(b) for b in PRESSUPOSTOS])
    ax.set_xlabel("Alertes al dia")
    ax.set_ylabel("Recall (mitjana dels tres plecs)")
    ax.set_title("Positius capturats segons el pressupost d'alertes (banda: rang entre llavors)")
    ax.set_ylim(0, None)
    estil.llegenda_dreta(ax)
    return estil.desa_figura(fig, "recall_pressupost", CARPETA)


def figura_tipologia(res, plt, linies, estil, models=("e2", "e3", "e4", "e4_s6")):
    prefix = "recall240_tipologia_"
    noms = sorted(
        {k[2][len(prefix) :] for k in res if k[2].startswith(prefix) and k[1] == "mitjana"}
        - {"sense_tipologia"}
    )
    categories = [(n, f"{prefix}{n}") for n in noms] + [
        ("Sense tipologia", f"{prefix}sense_tipologia")
    ]
    presents = [m for m in models if (f"{m}:0", "mitjana", "recall240") in res]
    if not presents or not noms:
        return []
    etiquetes = {**dict(ESGLAONS), "e4_s6": "E4 S6"}
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(categories) + 1.4))
    h = 0.8 / len(presents)
    ys = np.arange(len(categories))[::-1]
    linies.append("tipologia (llavor 0, punt [IC 95 %])")
    for j, m in enumerate(presents):
        for y, (nom, clau) in zip(ys, categories, strict=True):
            v = res.get((f"{m}:0", "mitjana", clau))
            if v is None:
                continue
            yy = y + (len(presents) - 1) / 2 * h - j * h
            ax.barh(
                yy,
                v[0],
                h,
                color=estil.PALETA[j],
                edgecolor="white",
                linewidth=1,
            )
            ax.hlines(yy, v[1], v[2], color=estil.TEXT, linewidth=1)
            linies.append(f"  {etiquetes[m]} {nom}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    ax.set_yticks(ys)
    ax.set_yticklabels([c[0] for c in categories])
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Recall a 240 alertes al dia (llavor 0, mitjana dels plecs, IC 95 %)")
    ax.set_title("Recall per tipologia de blanqueig")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=estil.PALETA[j], label=etiquetes[m]) for j, m in enumerate(presents)],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    return estil.desa_figura(fig, "tipologia", CARPETA)


def punts_pr(puntuacions, y):
    """Corba precisió-recall exacta amb empats (un punt per llindar diferent)."""
    ordre = np.argsort(-puntuacions, kind="mergesort")
    s, yy = puntuacions[ordre], y[ordre].astype(float)
    vp = np.cumsum(yy)
    darrers = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    vp, n = vp[darrers], darrers + 1.0
    return vp / max(vp[-1], 1.0), vp / n


def figura_pr(plt, linies, estil, plec="F3", models=("e1", "e2", "e3", "e4", "e4_s6")):
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.models.paritat import context_prova

    ctx, plecs, _ = context_prova()
    p = {f.nom: f for f in plecs}[plec]
    y = ctx.y[p.prova]
    etiquetes = {**dict(ESGLAONS), "e4_s6": "E4 S6"}
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    linies.append(f"pr_{plec} (AP sense estandarditzar al plec, llavor 0)")
    for j, m in enumerate(models):
        ruta = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / m / f"{plec}_s0.npz"
        if not ruta.exists():
            continue
        r, pr = punts_pr(np.load(ruta)["prova"].astype(float), y)
        ax.plot(r, pr, color=estil.PALETA[j], linewidth=2, label=etiquetes[m])
        linies.append(f"  {etiquetes[m]}: AP {float((np.diff(np.r_[0.0, r]) * pr).sum()):.4f}")
    ax.axhline(
        float(y.mean()), color=estil.GRIS, linestyle=":", linewidth=1.2, label="Prevalença del plec"
    )
    ax.set_yscale("log")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisió (escala logarítmica)")
    ax.set_title(f"Corbes precisió-recall al plec {plec} (llavor 0)")
    estil.llegenda_dreta(ax)
    return estil.desa_figura(fig, f"pr_{plec}", CARPETA)


def figures_tasca(arguments: list[str]) -> int:
    """Tasca «bloc5 figures»."""
    from tfm_aml.memoria import estil

    lector = argparse.ArgumentParser(prog="bloc5 figures")
    lector.add_argument("--pr", action="store_true", help="afegeix les corbes precisió-recall")
    lector.add_argument("--plec", default="F3", choices=PLECS)
    opcions = lector.parse_args(arguments)
    res = carrega_resultats(RUTA_INFORMES_PROTOCOL / ETIQUETA)
    if not res:
        raise SystemExit(f"No hi ha cap resultats_llargs*.csv a reports/protocol/{ETIQUETA}.")
    estil.aplica_estil()
    plt = estil.plt
    linies, fetes = [], []
    for funcio in (
        figura_escala,
        figura_plecs,
        figura_variants,
        figura_pressupost,
        figura_tipologia,
    ):
        rutes = funcio(res, plt, linies, estil)
        if rutes:
            fetes += rutes
        else:
            registre.info(f"  {funcio.__name__}: falten resultats, no s'ha fet")
    if opcions.pr:
        fetes += figura_pr(plt, linies, estil, plec=opcions.plec)
    sortida = estil.RUTA_FIGURES / CARPETA / "xifres.txt"
    sortida.parent.mkdir(parents=True, exist_ok=True)
    sortida.write_text("\n".join(linies) + "\n", encoding="utf-8")
    for linia in linies:
        registre.info(linia)
    registre.info(f"Escrit: {len(fetes)} fitxers de figura i {sortida}")
    return 0
