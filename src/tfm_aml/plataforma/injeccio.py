"""Bloc 10b (D15 i D27): patrons coneguts injectats al flux.

Mateixa construcció que el sistema antic (D15), amb la mateixa seqüència de nombres aleatoris:
40 patrons (FAN-OUT, FAN-IN, CYCLE i SCATTER-GATHER, amb els formats ACH i Wire, 5 repeticions,
llavor 2026), amb comptes nous que només es relacionen entre ells. Així no alteren cap variable ni
cap veïnatge de les transaccions originals, i la paritat d'aquestes es manté.
"""

from datetime import timedelta

import numpy as np
import polars as pl

from tfm_aml.plataforma.especificacio import ESPECIFICACIO_D15

POTES = {"FAN-OUT": 6, "FAN-IN": 6, "CYCLE": 5, "SCATTER-GATHER": 8}


def potes(tipologia: str, k: int) -> list[tuple[int, int]]:
    """Arestes (origen, destí) entre comptes locals, en ordre temporal."""
    if tipologia == "FAN-OUT":
        return [(0, i) for i in range(1, k + 1)]
    if tipologia == "FAN-IN":
        return [(i, 0) for i in range(1, k + 1)]
    if tipologia == "CYCLE":
        return [(i, (i + 1) % k) for i in range(k)]
    if tipologia == "SCATTER-GATHER":
        m = k // 2
        return [(0, i) for i in range(1, m + 1)] + [(i, m + 1) for i in range(1, m + 1)]
    raise ValueError(f"Tipologia desconeguda: {tipologia}")


def fila(id_tx: int, ts, origen: str, desti: str, import_usd: float, format_: str, moneda: str):
    return {
        "id_transaccio": id_tx,
        "timestamp": ts,
        "compte_origen": origen,
        "compte_desti": desti,
        "amount_paid": import_usd,
        "payment_currency": moneda,
        "payment_format": format_,
        "import_pagat_usd": import_usd,
        "import_rebut_usd": import_usd,
        "log_import": float(np.log10(max(import_usd, 1e-9))),
        "mateix_banc": False,
        "moneda_diferent": False,
        "autobucle": False,
    }


def genera(inici, final, primer_id: int, esquema, especificacio=None):
    """(transaccions amb l'esquema del flux, {id: patró}, llista de patrons)."""
    e = ESPECIFICACIO_D15["injeccio"] if especificacio is None else especificacio
    rng = np.random.default_rng(int(e["llavor"]))
    combinacions = [
        (t, f, r)
        for t in e["tipologies"]
        for f in e["formats"]
        for r in range(int(e["repeticions"]))
    ]
    durada = (final - inici).total_seconds() - 3 * 3600
    inicis = np.sort(rng.uniform(1800, max(durada, 3600), len(combinacions)))
    ordre = rng.permutation(len(combinacions))
    files, patro_de, patrons = [], {}, []
    id_tx = int(primer_id)
    for p, idx in enumerate(ordre):
        tipologia, format_, repeticio = combinacions[idx]
        arestes = potes(tipologia, POTES[tipologia])
        t0 = (inici + timedelta(seconds=float(inicis[p]))).replace(second=0, microsecond=0)
        base = float(rng.uniform(*e["import_usd"]))
        nom = f"P{p:03d}"
        for j, (a, c) in enumerate(arestes):
            factor = 0.99 ** (j if tipologia == "CYCLE" else 0)
            import_usd = round(base * float(rng.uniform(0.97, 1.0)) * factor, 2)
            ts = t0 + timedelta(minutes=int(7 * j + rng.integers(0, 4)))
            files.append(
                fila(
                    id_tx,
                    ts,
                    f"INJ{p:03d}_{a:02d}",
                    f"INJ{p:03d}_{c:02d}",
                    import_usd,
                    format_,
                    e["moneda"],
                )
            )
            patro_de[id_tx] = nom
            id_tx += 1
        patrons.append(
            {
                "patro": nom,
                "tipologia": tipologia,
                "format": format_,
                "repeticio": int(repeticio),
                "potes": len(arestes),
                "inici": t0.strftime("%Y-%m-%d %H:%M"),
            }
        )
    taula = pl.DataFrame(files).select([pl.col(c).cast(esquema[c]) for c in esquema.names()])
    return taula, patro_de, patrons
