"""Bloc 4a: comprovacions pròpies dels grups 2 i 3, abans de construir la matriu.

Grup 2: truncament amb les cinc finestres candidates. Es calculen les variables amb les primeres
hores_tram hores i amb les primeres hores_tall; les files comunes han de ser idèntiques (si una
variable del passat canviés en esborrar el futur, faria servir informació futura).

Grup 3: el mateix truncament per a les vuit variables del graf, més l'equivalència entre
l'historial de la parella calculat amb EstatGraf i la versió vectoritzada independent, i el
temps per fila (rellevant per al servei en temps real).
"""

import argparse
import time
from datetime import timedelta

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.variables import comportament, graf

registre = missatges.obte(__name__)


def columnes_diferents(a: pl.DataFrame, b: pl.DataFrame, columnes, tolerancia=0.0) -> list[str]:
    dolentes = []
    for c in columnes:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if tolerancia:
            iguals = np.allclose(x, y, rtol=tolerancia, atol=0.0, equal_nan=True)
        else:
            iguals = np.array_equal(x, y, equal_nan=True)
        if not iguals:
            dolentes.append(c)
    return dolentes


def trams(taula: pl.DataFrame, hores_tram: float, hores_tall: float):
    t0 = taula["timestamp"].min()
    complet = taula.filter(pl.col("timestamp") < t0 + timedelta(hours=hores_tram))
    tallat = complet.filter(pl.col("timestamp") <= t0 + timedelta(hours=hores_tall))
    return complet, tallat


def comprova_comportament(taula: pl.DataFrame, hores_tram, hores_tall, finestres) -> list[str]:
    complet, tallat = trams(taula, hores_tram, hores_tall)
    registre.info(
        f"Grup 2: tram complet {complet.height} files, tram tallat {tallat.height} "
        f"(fins a l'origen + {hores_tall:g} h); finestres {', '.join(finestres)}"
    )
    inici = time.perf_counter()
    a = comportament.comportament(complet, finestres)
    b = comportament.comportament(tallat, finestres)
    a = a.join(tallat.select("id_transaccio"), on="id_transaccio", how="inner").sort(
        "id_transaccio"
    )
    columnes = [c for c in a.columns if c != "id_transaccio"]
    dolentes = columnes_diferents(a, b.sort("id_transaccio"), columnes)
    registre.info(
        f"  càlcul {time.perf_counter() - inici:.0f} s; {len(columnes)} variables comparades"
    )
    nan = {c: float(np.isnan(a[c].to_numpy()).mean()) for c in columnes}
    amb_nan = ", ".join(f"{c} {v:.4f}" for c, v in nan.items() if v > 0) or "cap"
    registre.info(f"  variables amb NaN (fracció): {amb_nan}")
    registre.info(
        "  TRUNCAMENT DEL GRUP 2: "
        + ("correcte" if not dolentes else f"FALLA a {', '.join(dolentes)}")
    )
    return dolentes


def comprova_graf(taula: pl.DataFrame, hores_tram, hores_tall, hores, tope) -> list[str]:
    complet, tallat = trams(taula, hores_tram, hores_tall)
    registre.info(
        f"Grup 3: tram complet {complet.height} files, tram tallat {tallat.height} "
        f"(fins a l'origen + {hores_tall:g} h); finestra {hores} h, tope {tope}"
    )
    inici = time.perf_counter()
    a = graf.calcula_graf(complet, hores, tope)
    segons_complet = time.perf_counter() - inici
    inici = time.perf_counter()
    b = graf.calcula_graf(tallat, hores, tope)
    segons_tallat = time.perf_counter() - inici
    registre.info(
        f"  temps: tram complet {segons_complet:.0f} s "
        f"({1e6 * segons_complet / max(complet.height, 1):.1f} microsegons per fila), "
        f"tram tallat {segons_tallat:.0f} s"
    )
    noms = graf.noms_variables(hores)
    a_tallat = a.join(tallat.select("id_transaccio"), on="id_transaccio", how="inner").sort(
        "id_transaccio"
    )
    dolentes = columnes_diferents(a_tallat, b, noms)
    historial = [f"g3_{n}" for n in graf.HISTORIAL]
    vectoritzada = graf.historial_parella_vectoritzat(complet)
    dolentes_v = columnes_diferents(
        a.select("id_transaccio", *historial), vectoritzada, historial, tolerancia=1e-6
    )
    for c in noms:
        x = a[c].to_numpy().astype(np.float64)
        valids = x[~np.isnan(x)]
        mitjana = valids.mean() if len(valids) else float("nan")
        maxim = valids.max() if len(valids) else float("nan")
        registre.info(
            f"  {c}: fracció no nul·la {np.mean(np.nan_to_num(x) != 0):.4f}; fracció NaN "
            f"{np.mean(np.isnan(x)):.4f}; mitjana {mitjana:.4f}; màxim {maxim:.1f}"
        )
    registre.info(
        "  Equivalència amb la versió vectoritzada (historial de la parella): "
        + ("correcta" if not dolentes_v else f"FALLA a {', '.join(dolentes_v)}")
    )
    registre.info(
        "  TRUNCAMENT DEL GRUP 3: "
        + ("correcte" if not dolentes else f"FALLA a {', '.join(dolentes)}")
    )
    return dolentes + dolentes_v


def comprova_grups(arguments: list[str]) -> int:
    """Tasca «bloc4 comprova-grups»."""
    lector = argparse.ArgumentParser(prog="bloc4 comprova-grups")
    lector.add_argument("--hores-tram-grup2", type=float, default=120.0)
    lector.add_argument("--hores-tall-grup2", type=float, default=72.0)
    lector.add_argument("--hores-tram-grup3", type=float, default=72.0)
    lector.add_argument("--hores-tall-grup3", type=float, default=48.0)
    opcions = lector.parse_args(arguments)
    from tfm_aml.eda.comu import carrega_taula

    columnes = sorted(set(comportament.COLUMNES_ENTRADA).union(graf.COLUMNES_ENTRADA))
    taula = carrega_taula().select(columnes).sort("id_transaccio")
    dolentes = comprova_comportament(
        taula,
        opcions.hores_tram_grup2,
        opcions.hores_tall_grup2,
        tuple(comportament.HORES_FINESTRA),
    )
    dolentes += comprova_graf(
        taula, opcions.hores_tram_grup3, opcions.hores_tall_grup3, graf.HORES_GRAF, graf.TOPE
    )
    return 1 if dolentes else 0
