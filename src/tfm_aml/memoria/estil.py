"""Estil comú de les figures de la memòria.

Decisions (ESTIL.md): la llegenda sempre fora de l'àrea del gràfic; eixos i títols en català
amb accents i ç; punt decimal i cap separador de milers; cada figura en PDF (per a LaTeX) i en
PNG (per previsualitzar-la). La paleta categòrica és la de referència de vuit tons validada per
a daltonisme; els tons s'assignen sempre en el mateix ordre i el gris queda per a les categories
residuals (sense tipologia) i per a les referències. Per coherència entre figures, el blau
és sempre el lícit o normal i el taronja l'il·lícit o implicat.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from tfm_aml.configuracio import RUTA_INFORMES  # noqa: E402

RUTA_FIGURES = RUTA_INFORMES / "figures"

PALETA = [
    "#257de0",  # blau
    "#f47230",  # taronja
    "#00b894",  # aiguamarina
    "#f2a600",  # groc
    "#ee7fac",  # magenta
    "#008a17",  # verd
    "#6a4ce2",  # violeta
    "#ec4647",  # vermell
]
GRIS = "#8c8c8c"
TEXT = "#191919"
TEXT_SECUNDARI = "#666666"
REIXA = "#e6e6e6"

ETIQUETES_FORMAT = {
    "ACH": "ACH",
    "Bitcoin": "Bitcoin",
    "Cash": "Efectiu",
    "Cheque": "Xec",
    "Credit Card": "Targeta de crèdit",
    "Reinvestment": "Reinversió",
    "Wire": "Transferència",
}
ETIQUETES_TIPOLOGIA = {"sense_tipologia": "Sense tipologia", "licita": "Lícita"}


def aplica_estil() -> None:
    """Fixa els paràmetres de matplotlib comuns a totes les figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            # Signe menys ASCII als eixos: cap guió llarg (U+2212) a les figures.
            "axes.unicode_minus": False,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.edgecolor": TEXT_SECUNDARI,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT_SECUNDARI,
            "ytick.color": TEXT_SECUNDARI,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": REIXA,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.formatter.use_locale": False,
            "axes.formatter.useoffset": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def text_decimal(valor: float, _posicio=None) -> str:
    """Número en notació decimal amb punt i sense separador de milers (0.001, 10000)."""
    return np.format_float_positional(valor, trim="-")


def eix_decimal(eix) -> None:
    """Etiquetes decimals en un eix logarítmic, en lloc de la notació 10^k o a×10^k."""
    eix.set_major_formatter(FuncFormatter(text_decimal))
    eix.set_minor_formatter(NullFormatter())


def llegenda_dreta(ax: Axes, **opcions) -> None:
    """Llegenda a la dreta de l'eix, fora de l'àrea del gràfic."""
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, **opcions)


def llegenda_sobre(ax: Axes, columnes: int = 2, **opcions) -> None:
    """Llegenda damunt de l'eix, fora de l'àrea del gràfic."""
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=columnes, borderaxespad=0.0, **opcions
    )


def llegenda_figura(fig: Figure, maneigs: Sequence, etiquetes: Sequence[str]) -> None:
    """Llegenda única a la dreta de tota la figura (per a figures de diversos panells)."""
    fig.legend(maneigs, etiquetes, loc="center left", bbox_to_anchor=(1.0, 0.5))


def desa_figura(fig: Figure, nom: str, carpeta: str, ruta: Optional[Path] = None) -> list[Path]:
    """Desa la figura en PDF i en PNG a reports/figures/<carpeta> i la tanca.

    Retorna:
        Les dues rutes escrites.
    """
    desti = (ruta or RUTA_FIGURES) / carpeta
    desti.mkdir(parents=True, exist_ok=True)
    rutes = [desti / f"{nom}.pdf", desti / f"{nom}.png"]
    for fitxer in rutes:
        fig.savefig(fitxer, bbox_inches="tight", metadata=metadades(fitxer))
    plt.close(fig)
    return rutes


def metadades(fitxer: Path) -> dict:
    """Metadades sense data, perquè el PDF sigui idèntic en cada execució."""
    if fitxer.suffix == ".pdf":
        return {"CreationDate": None, "Producer": None}
    return {"Software": None}
