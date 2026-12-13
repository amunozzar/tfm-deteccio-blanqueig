"""Bloc 2: figures de l'anàlisi exploratòria.

Les figures només llegeixen les taules que han desat les tasques de càlcul; així es pot canviar
l'estil sense tornar a calcular res, i la paritat amb el projecte antic es comprova sobre les
xifres i no sobre les imatges.
"""

import json
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tfm_aml.configuracio import carrega_yaml
from tfm_aml.eda.comu import RUTA_EDA, SENSE_TIPOLOGIA, informa
from tfm_aml.memoria.estil import (
    ETIQUETES_FORMAT,
    ETIQUETES_TIPOLOGIA,
    GRIS,
    PALETA,
    TEXT,
    TEXT_SECUNDARI,
    aplica_estil,
    desa_figura,
    eix_decimal,
    llegenda_dreta,
    llegenda_figura,
    llegenda_sobre,
    plt,
)

CARPETA = "eda"
FORMAT_DIA = mdates.DateFormatter("%d/%m")
CENTRE_DIA = mdates.HourLocator(byhour=12)


def llegeix(seccio: str, nom: str) -> pl.DataFrame:
    return pl.read_csv(RUTA_EDA / seccio / nom, try_parse_dates=True)


def marques_referencia() -> dict[str, datetime]:
    """Talls de la partició i inici del tram final, per marcar-los a les figures temporals."""
    tipus = carrega_yaml("tipus_canvi.yaml")
    resum = json.loads((RUTA_EDA / "temporal" / "resum.json").read_text(encoding="utf-8"))
    return {
        "Final de l'entrenament": datetime.strptime(tipus["final_entrenament"], "%Y-%m-%d %H:%M"),
        "Final de la validació": datetime.strptime(tipus["final_validacio"], "%Y-%m-%d %H:%M"),
        "Inici del tram final": datetime.strptime(resum["tall_final"], "%Y-%m-%d %H:%M:%S"),
    }


ESTILS_REFERENCIA = {
    "Final de l'entrenament": ("--", TEXT_SECUNDARI),
    "Final de la validació": (":", TEXT_SECUNDARI),
    "Inici del tram final": ("-.", TEXT),
}


def dibuixa_referencies(ax, marques: dict[str, datetime]) -> list[Line2D]:
    linies = []
    for nom, moment in marques.items():
        estil, color = ESTILS_REFERENCIA[nom]
        linies.append(ax.axvline(moment, ls=estil, color=color, lw=1.0, label=nom))
    return linies


# Figura 1: prevalença per format de pagament


def figura_prevalenca_format() -> None:
    taula = llegeix("etiquetes", "prevalenca_per_payment_format.csv").sort("prevalenca")
    resum = json.loads((RUTA_EDA / "etiquetes" / "resum.json").read_text(encoding="utf-8"))
    etiquetes = [ETIQUETES_FORMAT.get(f, f) for f in taula["payment_format"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    valors = taula["prevalenca"].to_numpy()
    posicions = np.arange(len(etiquetes))
    positius = valors > 0
    ax.barh(
        posicions[positius],
        valors[positius],
        color=PALETA[0],
        height=0.6,
        label="Prevalença del format",
    )
    ax.axvline(
        resum["prevalenca"], color=TEXT_SECUNDARI, ls="--", lw=1.0, label="Prevalença global"
    )
    ax.set_yticks(posicions, etiquetes)
    ax.set_xscale("log")
    extrems = np.concatenate([valors[positius], [resum["prevalenca"]]])
    ax.set_xlim(10 ** np.floor(np.log10(extrems.min())), 10 ** np.ceil(np.log10(extrems.max())))
    ax.set_ylim(-0.6, len(etiquetes) - 0.4)
    eix_decimal(ax.xaxis)
    for posicio in posicions[~positius]:
        ax.text(
            0.01,
            posicio,
            "cap positiu",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=TEXT_SECUNDARI,
            fontsize=8,
        )
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Prevalença (escala logarítmica)")
    ax.set_title("Prevalença de blanqueig per format de pagament")
    llegenda_dreta(ax)
    desa_figura(fig, "prevalenca_per_format", CARPETA)


# Figura 2: positius per dia i tipologia


def ordre_tipologies(taula: pl.DataFrame) -> list[str]:
    """Tipologies de més a menys positius, amb «sense tipologia» al final."""
    totals = taula.select("tipologia", pl.sum_horizontal(pl.exclude("tipologia")).alias("t"))
    ordre = totals.sort(["t", "tipologia"], descending=[True, False])["tipologia"].to_list()
    return [t for t in ordre if t != SENSE_TIPOLOGIA] + [t for t in ordre if t == SENSE_TIPOLOGIA]


def figura_tipologies_dia(marques: dict[str, datetime]) -> None:
    taula = llegeix("etiquetes", "tipologies_per_dia.csv")
    dies = [c for c in taula.columns if c != "tipologia"]
    centres = [datetime.strptime(d, "%Y-%m-%d") + timedelta(hours=12) for d in dies]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    base = np.zeros(len(dies))
    files = {r["tipologia"]: r for r in taula.iter_rows(named=True)}
    for index, tipologia in enumerate(ordre_tipologies(taula)):
        valors = np.array([files[tipologia][d] for d in dies], dtype=float)
        color = GRIS if tipologia == SENSE_TIPOLOGIA else PALETA[index % len(PALETA)]
        etiqueta = ETIQUETES_TIPOLOGIA.get(tipologia, tipologia)
        ax.bar(
            centres,
            valors,
            bottom=base,
            width=0.8,
            color=color,
            label=etiqueta,
            edgecolor="white",
            linewidth=0.4,
        )
        base += valors
    dibuixa_referencies(ax, marques)
    ax.xaxis.set_major_formatter(FORMAT_DIA)
    ax.xaxis.set_major_locator(CENTRE_DIA)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    ax.set_xlabel("Dia")
    ax.set_ylabel("Transaccions de blanqueig")
    ax.set_title("Transaccions de blanqueig per dia i tipologia")
    llegenda_dreta(ax)
    desa_figura(fig, "tipologies_per_dia", CARPETA)


# Figura 3: volum, positius i prevalença per dia


def figura_volum_diari(marques: dict[str, datetime]) -> None:
    taula = llegeix("temporal", "per_dia.csv")
    centres = [datetime.combine(d, datetime.min.time()) + timedelta(hours=12) for d in taula["dia"]]
    colors = [PALETA[6] if t else PALETA[0] for t in taula["tram_final"]]
    fig, eixos = plt.subplots(3, 1, figsize=(7.5, 6.0), sharex=True)
    panells = [
        ("n_transaccions", "Transaccions", True),
        ("n_positius", "Transaccions de blanqueig", False),
        ("prevalenca", "Prevalença", True),
    ]
    for ax, (columna, etiqueta, logaritmica) in zip(eixos, panells, strict=True):
        ax.bar(centres, taula[columna].to_list(), width=0.8, color=colors)
        if logaritmica:
            ax.set_yscale("log")
            eix_decimal(ax.yaxis)
        ax.set_ylabel(etiqueta)
        linies = dibuixa_referencies(ax, marques)
    eixos[0].set_title("Volum, blanqueig i prevalença per dia")
    eixos[-1].xaxis.set_major_formatter(FORMAT_DIA)
    eixos[-1].xaxis.set_major_locator(CENTRE_DIA)
    plt.setp(eixos[-1].get_xticklabels(), rotation=60, ha="right")
    eixos[-1].set_xlabel("Dia")
    maneigs = [Patch(color=PALETA[0]), Patch(color=PALETA[6]), *linies]
    noms = ["Dia del nucli", "Dia del tram final", *marques]
    llegenda_figura(fig, maneigs, noms)
    fig.tight_layout()
    desa_figura(fig, "volum_diari", CARPETA)


# Figura 4: tram final per hora


def figura_tram_final(marques: dict[str, datetime]) -> None:
    taula = llegeix("temporal", "per_hora.csv")
    hores = taula["inici_hora"].to_list()
    positius = taula["n_positius"].to_numpy().astype(float)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(hores, taula["n"].to_list(), color=PALETA[0], lw=1.2, label="Transaccions per hora")
    ax.plot(
        hores,
        np.where(positius > 0, positius, np.nan),
        color=PALETA[1],
        lw=1.2,
        label="Transaccions de blanqueig per hora",
    )
    dibuixa_referencies(ax, marques)
    ax.set_yscale("log")
    eix_decimal(ax.yaxis)
    ax.xaxis.set_major_formatter(FORMAT_DIA)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    ax.set_xlabel("Dia")
    ax.set_ylabel("Transaccions (escala logarítmica)")
    ax.set_title("Volum per hora i inici del tram final")
    llegenda_dreta(ax)
    desa_figura(fig, "tram_final_per_hora", CARPETA)


# Figura 5: perfil horari


def figura_perfil_horari() -> None:
    taula = llegeix("temporal", "perfil_horari.csv")
    hores = taula["hora"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.bar(hores - 0.2, taula["quota_licites"].to_numpy(), 0.4, color=PALETA[0], label="Lícites")
    ax.bar(
        hores + 0.2, taula["quota_illicites"].to_numpy(), 0.4, color=PALETA[1], label="Il·lícites"
    )
    ax.set_xticks(np.arange(24))
    ax.set_xlim(-0.7, 23.7)
    ax.set_xlabel("Hora del dia")
    ax.set_ylabel("Quota de transaccions de la classe")
    ax.set_title("Perfil horari de les transaccions lícites i il·lícites (nucli)")
    llegenda_dreta(ax)
    desa_figura(fig, "perfil_horari", CARPETA)


# Figura 6: graus dels comptes


def histograma_logaritmic(
    ax, graus: np.ndarray, comptes: np.ndarray, color: str, etiqueta: str
) -> None:
    positius = graus > 0
    graus, comptes = graus[positius], comptes[positius]
    vores = np.logspace(0, np.log10(graus.max() + 1), 40)
    alcades, vores = np.histogram(graus, bins=vores, weights=comptes)
    centres = np.sqrt(vores[:-1] * vores[1:])
    densitat = alcades / np.diff(vores)
    visibles = densitat > 0
    ax.loglog(
        centres[visibles], densitat[visibles], marker="o", ms=3, lw=1.0, color=color, label=etiqueta
    )


def distribucio_acumulada(
    ax, graus: np.ndarray, comptes: np.ndarray, color: str, etiqueta: str
) -> None:
    ordre = np.argsort(graus)
    acumulada = np.cumsum(comptes[ordre]) / comptes.sum()
    ax.step(graus[ordre], acumulada, where="post", color=color, lw=1.2, label=etiqueta)


def figura_graus() -> None:
    taula = llegeix("xarxa", "distribucio_graus.csv")

    def serie(grup: str, variable: str) -> tuple[np.ndarray, np.ndarray]:
        dades = taula.filter((pl.col("grup") == grup) & (pl.col("variable") == variable))
        return dades["grau"].to_numpy(), dades["n_comptes"].to_numpy()

    fig, (esquerra, dreta) = plt.subplots(1, 2, figsize=(8.0, 3.6), layout="constrained")
    histograma_logaritmic(esquerra, *serie("tots", "n_sortints"), PALETA[2], "Grau de sortida")
    histograma_logaritmic(esquerra, *serie("tots", "n_entrants"), PALETA[6], "Grau d'entrada")
    esquerra.set_xlabel("Grau (escala logarítmica)")
    esquerra.set_ylabel("Densitat de comptes")
    esquerra.grid(axis="x")
    llegenda_sobre(esquerra)
    distribucio_acumulada(dreta, *serie("implicats", "n_sortints"), PALETA[1], "Comptes implicats")
    distribucio_acumulada(dreta, *serie("normals", "n_sortints"), PALETA[0], "Comptes normals")
    dreta.set_xscale("symlog")
    dreta.set_xlabel("Grau de sortida (escala logarítmica simètrica)")
    dreta.set_ylabel("Proporció acumulada de comptes")
    dreta.grid(axis="x")
    llegenda_sobre(dreta)
    fig.suptitle("Graus dels comptes a l'entrenament")
    desa_figura(fig, "graus_comptes", CARPETA)


def figures(arguments: list[str]) -> int:
    """Tasca «bloc2 figures»: dibuixa les sis figures de l'EDA a partir de les taules desades."""
    aplica_estil()
    marques = marques_referencia()
    figura_prevalenca_format()
    figura_tipologies_dia(marques)
    figura_volum_diari(marques)
    figura_tram_final(marques)
    figura_perfil_horari()
    figura_graus()
    informa("Figures de l'EDA: 6, en PDF i PNG a reports/figures/eda")
    return 0
