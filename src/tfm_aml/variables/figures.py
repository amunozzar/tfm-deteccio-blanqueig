"""Bloc 4: figures de les variables, amb l'estil comú de la memòria."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from tfm_aml.memoria.estil import (
    PALETA,
    TEXT,
    TEXT_SECUNDARI,
    aplica_estil,
    desa_figura,
    llegenda_sobre,
    plt,
)

CARPETA = "variables"
# Escala seqüencial d'un sol to, del blanc al blau de la paleta.
BLAUS = LinearSegmentedColormap.from_list("blaus", ["#ffffff", PALETA[0]])


def figura_finestres(res: dict) -> None:
    """Rellevància de cada finestra i correlació mitjana entre finestres."""
    aplica_estil()
    fig, (eix_r, eix_rho) = plt.subplots(1, 2, figsize=(9.0, 3.6), width_ratios=[1.2, 1.0])
    rell = res["rellevancia"]
    x = np.arange(rell.height)
    eix_r.bar(x, rell["R"].to_numpy(), width=0.6, color=PALETA[0], label="R a la validació")
    eix_r.plot(x, rell["R_m1"].to_numpy(), "o", color=TEXT, markersize=5, label="Primera meitat")
    eix_r.plot(
        x, rell["R_m2"].to_numpy(), "s", color=TEXT_SECUNDARI, markersize=5, label="Segona meitat"
    )
    eix_r.axhline(0.0, color=TEXT_SECUNDARI, linewidth=0.8)
    eix_r.set_xticks(x)
    eix_r.set_xticklabels(rell["finestra"].to_list())
    eix_r.set_xlabel("Finestra")
    eix_r.set_ylabel("R (AUC amb signe - 0.5, mitjana)")
    eix_r.set_title("Rellevància per finestra", pad=28)
    maneigs, etiquetes = eix_r.get_legend_handles_labels()
    ordre = [etiquetes.index(e) for e in ("R a la validació", "Primera meitat", "Segona meitat")]
    llegenda_sobre(
        eix_r,
        columnes=3,
        handles=[maneigs[i] for i in ordre],
        labels=[etiquetes[i] for i in ordre],
    )
    admissibles = res["admissibles"]
    n = len(admissibles)
    matriu = np.eye(n)
    for r in res["parelles"].iter_rows(named=True):
        i, j = admissibles.index(r["a"]), admissibles.index(r["b"])
        matriu[i, j] = matriu[j, i] = r["rho_mitjana"]
    imatge = eix_rho.imshow(matriu, vmin=0.0, vmax=1.0, cmap=BLAUS)
    eix_rho.grid(False)
    eix_rho.set_xticks(range(n))
    eix_rho.set_xticklabels(admissibles)
    eix_rho.set_yticks(range(n))
    eix_rho.set_yticklabels(admissibles)
    for i in range(n):
        for j in range(n):
            color = "#ffffff" if matriu[i, j] > 0.6 else TEXT
            eix_rho.text(j, i, f"{matriu[i, j]:.2f}", ha="center", va="center", color=color)
    triades = ", ".join(res["seleccio"][res["tau"]]["finestres"])
    eix_rho.set_title(
        f"Correlació de Spearman mitjana\n(triades amb tau {res['tau']}: {triades})", pad=10
    )
    barra = fig.colorbar(imatge, ax=eix_rho, fraction=0.046, pad=0.04)
    barra.set_label("rho mitjana")
    barra.outline.set_visible(False)
    fig.tight_layout()
    desa_figura(fig, "experiment_finestres", CARPETA)
