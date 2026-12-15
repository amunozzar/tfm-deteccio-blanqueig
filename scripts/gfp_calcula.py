"""Bloc 6: variables del Graph Feature Preprocessor (Snap ML) per a cada transacció (D19).

S'executa a l'entorn auxiliar venv-gfp de Linux o WSL (Python 3.11, snapml 1.15.6, numpy 1.26 i la
llibreria del sistema libgomp1): Snap ML no té paquets per a Python 3.13, i el paquet de Windows no
inclou la part compilada del preprocessador. No depèn del paquet tfm_aml: llegeix les arestes i la
configuració que escriu «bloc6 gfp-entrada» a data/interim/gfp i escriu un parquet que comprova
«bloc6 gfp-comprova» a l'entorn principal.

Semàntica temporal. El preprocessador insereix les arestes al graf i després en calcula els
patrons, de manera que una crida amb diverses arestes deixa que una aresta vegi les posteriors del
mateix lot. Per això les arestes s'envien d'una en una, en ordre de marca de temps; dins del mateix
minut, en ordre d'id_transaccio ascendent (ordre directe), descendent (ordre invers) o aleatori
(ordre aleatori, D20: una clau splitmix64 de l'id i d'una llavor fixa, que no depèn de cap versió de
numpy). Cada aresta veu, doncs, les anteriors i ella mateixa, i les del mateix minut que la
precedeixen en l'ordre.

Prova de truncament: es recalculen des de zero els prefixos que acaben a unes fraccions del total
(tallant a mig minut) i les variables de les arestes del prefix han de ser idèntiques a les de
l'execució completa. Si no ho són, l'execució s'atura sense escriure cap variable.

  ~/venv-gfp/bin/python scripts/gfp_calcula.py --ordre directe
  ~/venv-gfp/bin/python scripts/gfp_calcula.py --ordre invers
  ~/venv-gfp/bin/python scripts/gfp_calcula.py --ordre aleatori
  ~/venv-gfp/bin/python scripts/gfp_calcula.py --ordre directe --pilot     (prova pilot de temps)

Prova pilot: escalfa el graf amb les 24 hores anteriors al 40 % de les dades i mesura el temps de
300000 arestes; projecta el temps total. No escriu cap variable ni fa servir cap etiqueta.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

CARPETA = Path("data") / "interim" / "gfp"
SORTIDA = Path("data") / "processed"
TRUNCAMENTS = (0.01, 0.02)


def parametres(c: dict) -> dict:
    tw = int(c["finestra_segons"])
    p = {
        "num_threads": int(c["fils"]),
        "time_window": tw,
        "max_no_edges": -1,
        "vertex_stats": True,
        "vertex_stats_tw": tw,
        "vertex_stats_cols": [4],
        "vertex_stats_feats": [int(x) for x in c["estadistiques_vertex"]],
        "lc-cycle_len": int(c["longitud_cicles_simples"]),
    }
    for patro in ("fan", "degree", "scatter-gather", "temp-cycle", "lc-cycle"):
        actiu = patro in c["patrons"]
        p[patro] = actiu
        p[f"{patro}_tw"] = tw
        p[f"{patro}_bins"] = [int(x) for x in c["caixes"]]
    return p


MASCARA = (1 << 64) - 1


def barreja(ids: np.ndarray, llavor: int) -> np.ndarray:
    """Clau pseudoaleatòria splitmix64 de cada id (bijectiva: dos ids no tenen la mateixa clau)."""
    with np.errstate(over="ignore"):
        z = ids.astype(np.uint64) + np.uint64((int(llavor) * 0x9E3779B97F4A7C15) & MASCARA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def ordena(arestes: pl.DataFrame, ordre: str, llavor: Optional[int] = None) -> pl.DataFrame:
    if ordre == "aleatori":
        if llavor is None:
            raise ValueError("L'ordre aleatori necessita la llavor.")
        clau = barreja(arestes["id_transaccio"].to_numpy(), llavor)
        return (
            arestes.with_columns(pl.Series("clau", clau, dtype=pl.UInt64))
            .sort(["segons", "clau"])
            .drop("clau")
        )
    return arestes.sort(["segons", "id_transaccio"], descending=[False, ordre == "invers"])


def empremta_ordre(ids) -> str:
    """SHA-256 de la seqüència d'ids en l'ordre de càlcul."""
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def calcula(matriu: np.ndarray, p: dict, avis=None) -> np.ndarray:
    from snapml import GraphFeaturePreprocessor

    g = GraphFeaturePreprocessor()
    g.set_params(p)
    n = len(matriu)
    sortida = None
    inici = time.perf_counter()
    for i in range(n):
        fila = g.transform(matriu[i : i + 1].copy())[0, matriu.shape[1] :]
        if sortida is None:
            sortida = np.empty((n, len(fila)), dtype=np.float32)
        sortida[i] = fila
        if avis and (i + 1) % 500_000 == 0:
            avis(f"  {i + 1} de {n} arestes, {time.perf_counter() - inici:.0f} s")
    return sortida if sortida is not None else np.empty((0, 0))


def matriu_arestes(arestes: pl.DataFrame) -> np.ndarray:
    return np.ascontiguousarray(
        arestes.select(
            pl.col("id_transaccio").cast(pl.Float64),
            pl.col("origen").cast(pl.Float64),
            pl.col("desti").cast(pl.Float64),
            pl.col("segons").cast(pl.Float64),
            pl.col("import").cast(pl.Float64),
        ).to_numpy()
    )


def talls(segons: np.ndarray, fraccions) -> list[int]:
    """Posició de tall per a cada fracció, desplaçada al mig del minut si n'hi ha prou arestes."""
    sortida = []
    for f in fraccions:
        k = max(1, int(len(segons) * f))
        inici = int(np.searchsorted(segons, segons[k], side="left"))
        final = int(np.searchsorted(segons, segons[k], side="right"))
        if final - inici >= 2:
            k = (inici + final) // 2
        sortida.append(k)
    return sortida


def pilot(arestes: pl.DataFrame, p: dict, inici: float, n: int, finestra: int) -> int:
    from snapml import GraphFeaturePreprocessor

    m = matriu_arestes(arestes)
    k = int(len(m) * inici)
    escalfa = int(np.searchsorted(m[:, 3], m[k, 3] - finestra, side="left"))
    g = GraphFeaturePreprocessor()
    g.set_params(p)
    t = time.perf_counter()
    for i in range(escalfa, k):
        g.transform(m[i : i + 1].copy())
    t_escalfament = time.perf_counter() - t
    final = min(len(m), k + n)
    t = time.perf_counter()
    for i in range(k, final):
        g.transform(m[i : i + 1].copy())
    t_mesura = time.perf_counter() - t
    per_aresta = t_mesura / max(final - k, 1)
    print(
        f"Prova pilot: escalfament de {k - escalfa} arestes en {t_escalfament:.0f} s; "
        f"{final - k} arestes mesurades en {t_mesura:.0f} s ({per_aresta * 1e6:.0f} us per aresta)"
    )
    print(
        f"Projecció per a {len(m)} arestes: {per_aresta * len(m) / 3600:.2f} h per ordenació "
        "(sense comptar la prova de truncament)"
    )
    return 0


def main(arguments=None) -> int:
    lector = argparse.ArgumentParser(prog="gfp_calcula")
    lector.add_argument("--ordre", choices=["directe", "invers", "aleatori"], required=True)
    lector.add_argument("--carpeta", default=str(CARPETA))
    lector.add_argument("--pilot", action="store_true", help="prova pilot de temps")
    lector.add_argument("--inici-pilot", type=float, default=0.4)
    lector.add_argument("--arestes-pilot", type=int, default=300_000)
    opcions = lector.parse_args(arguments)
    import snapml

    carpeta = Path(opcions.carpeta)
    c = json.loads((carpeta / "configuracio.json").read_text(encoding="utf-8"))
    noms = c["noms"]
    prefix = c["prefix"].get(opcions.ordre)
    llavor = c.get("llavor_aleatori")
    if prefix is None or (opcions.ordre == "aleatori" and llavor is None):
        raise SystemExit(
            "La configuració de data/interim/gfp és anterior a l'ordre aleatori: torna a executar "
            "«bloc6 gfp-entrada» a Windows."
        )
    p = parametres(c)
    arestes = ordena(pl.read_parquet(carpeta / "arestes.parquet"), opcions.ordre, llavor)
    if opcions.pilot:
        return pilot(
            arestes, p, opcions.inici_pilot, opcions.arestes_pilot, int(c["finestra_segons"])
        )
    m = matriu_arestes(arestes)
    print(
        f"Snap ML {snapml.__version__}, numpy {np.__version__}, "
        f"Python {platform.python_version()}; "
        f"{len(m)} arestes, ordre {opcions.ordre}, {len(noms)} variables",
        flush=True,
    )
    inici = time.perf_counter()
    x = calcula(m, p, avis=lambda s: print(s, flush=True))
    segons_total = time.perf_counter() - inici
    if x.shape[1] != len(noms):
        raise SystemExit(
            f"El preprocessador ha donat {x.shape[1]} columnes i n'esperàvem {len(noms)}."
        )
    print(f"Càlcul: {segons_total:.0f} s ({segons_total / max(len(m), 1) * 1e6:.0f} us per aresta)")
    proves = []
    for k in talls(m[:, 3], TRUNCAMENTS):
        y = calcula(m[:k], p)
        diferencia = float(np.max(np.abs(y - x[:k]))) if k else 0.0
        mateix_minut = int((m[:k, 3] == m[k - 1, 3]).sum()) if k else 0
        proves.append(
            {"arestes": k, "arestes_del_darrer_minut": mateix_minut, "diferencia": diferencia}
        )
        print(
            f"Truncament a {k} arestes ({mateix_minut} del darrer minut al prefix): diferència "
            f"màxima {diferencia:.1e}",
            flush=True,
        )
    if any(pr["diferencia"] != 0.0 for pr in proves):
        print("PROVA DE TRUNCAMENT: FALLA (les variables depenen d'arestes posteriors)")
        return 1
    taula = pl.DataFrame({"id_transaccio": arestes["id_transaccio"]}).hstack(
        pl.DataFrame(x, schema=[f"{prefix}{n}" for n in noms])
    )
    SORTIDA.mkdir(parents=True, exist_ok=True)
    taula.sort("id_transaccio").write_parquet(SORTIDA / f"variables_gfp_{opcions.ordre}.parquet")
    (carpeta / f"resum_{opcions.ordre}.json").write_text(
        json.dumps(
            {
                "ordre": opcions.ordre,
                "llavor": llavor if opcions.ordre == "aleatori" else None,
                "empremta_ordre": empremta_ordre(arestes["id_transaccio"].to_numpy()),
                "arestes": len(m),
                "segons": segons_total,
                "truncaments": proves,
                "versions": {
                    "snapml": snapml.__version__,
                    "numpy": np.__version__,
                    "polars": pl.__version__,
                    "python": platform.python_version(),
                },
                "signatura_configuracio": c["signatura"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Escrit: {SORTIDA / f'variables_gfp_{opcions.ordre}.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
