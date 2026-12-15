"""Bloc 6c: diagnòstic de l'ordre de les transaccions dins del minut (D20).

L'id_transaccio ordena per marca de temps i, dins del minut, per fila del CSV d'IBM. La regla C de
D19 va mostrar que aquest ordre influeix en les variables del Graph Feature Preprocessor. Aquesta
tasca descriu què representa l'ordre del fitxer, amb els criteris fixats a D20 abans de mirar-ho:

  0. Ordre global: quantes files del CSV tenen una marca de temps anterior a la fila precedent.
  a. Posició de les il·lícites. En els minuts amb transaccions il·lícites i lícites, la suma de
     rangs de les il·lícites es compara amb la seva esperança sota un ordre aleatori (estadístic
     de Wilcoxon estratificat per minut, van Elteren, 1960). Si el valor absolut de z supera 3, la
     posició dins del minut està associada a l'etiqueta.
  b. Agrupament. Parelles consecutives del mateix minut que comparteixen el compte d'origen, el
     de destí o l'etiqueta il·lícita, comparades amb el nombre esperat sota un ordre aleatori. Una
     ràtio superior a 2 indica que el fitxer agrupa aquestes transaccions.
  c. Ordre del flux. Parelles del mateix minut en què el destí de la primera és l'origen de la
     segona (els diners entren a un compte i en surten), sense cicles de dues arestes: proporció
     en què l'entrada té l'id més baix, amb l'interval de Wilson del 95 % (Wilson, 1927). Si el
     límit inferior supera 0,5, l'ordre segueix el flux; si el superior no arriba a 0,5, hi va en
     contra; si no, no es distingeix. Es calcula dins dels intents de blanqueig i per a totes.

No entrena cap model. Les etiquetes només es fan servir per descriure el fitxer.

  bloc6 diagnostic-ordre   reports/escala/ordre_minut.txt i ordre_minut.json
"""

import argparse
import json
import math

import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

RUTA_TXT = RUTA_INFORMES / "escala" / "ordre_minut.txt"
RUTA_JSON = RUTA_INFORMES / "escala" / "ordre_minut.json"
LLINDAR_Z = 3.0
LLINDAR_RATIO = 2.0


def carrega() -> pl.DataFrame:
    from tfm_aml.dades.ingesta import RUTA_TRANSACCIONS
    from tfm_aml.dades.tipologies import RUTA_TIPOLOGIES

    t = pl.read_parquet(
        RUTA_TRANSACCIONS,
        columns=[
            "id_transaccio",
            "fila_fitxer",
            "timestamp",
            "compte_origen",
            "compte_desti",
            "is_laundering",
        ],
    )
    tipologies = pl.read_parquet(RUTA_TIPOLOGIES).select(
        pl.col("id_transaccio").cast(t.schema["id_transaccio"]), "id_intent"
    )
    return t.join(tipologies, on="id_transaccio", how="left").sort("id_transaccio")


def ordre_global(t: pl.DataFrame) -> dict:
    s = t.sort("fila_fitxer")["timestamp"]
    enrere = int((s.diff().dt.total_seconds() < 0).sum()) if s.len() > 1 else 0
    return {"files": t.height, "files_enrere": enrere, "fraccio": enrere / max(t.height - 1, 1)}


def amb_rangs(t: pl.DataFrame) -> pl.DataFrame:
    return t.sort("id_transaccio").with_columns(
        pl.len().over("timestamp").cast(pl.Float64).alias("n"),
        pl.col("id_transaccio").rank("ordinal").over("timestamp").cast(pl.Float64).alias("r"),
        pl.col("is_laundering").cast(pl.Float64).sum().over("timestamp").alias("k"),
    )


def posicio(t: pl.DataFrame) -> dict:
    r = amb_rangs(t).filter((pl.col("k") > 0) & (pl.col("k") < pl.col("n")))
    if r.height == 0:
        return {"minuts_mixtos": 0, "z": 0.0, "associada": False}
    positiu = pl.col("is_laundering") == 1
    minuts = r.group_by("timestamp").agg(
        pl.col("r").filter(positiu).sum().alias("w"), pl.col("k").first(), pl.col("n").first()
    )
    esperanca = minuts["k"] * (minuts["n"] + 1) / 2
    variancia = minuts["k"] * (minuts["n"] - minuts["k"]) * (minuts["n"] + 1) / 12
    z = float((minuts["w"] - esperanca).sum() / math.sqrt(float(variancia.sum())))
    rel = r.with_columns(((pl.col("r") - 1) / (pl.col("n") - 1)).alias("rel"))
    p, q = rel.filter(positiu), rel.filter(~positiu)
    return {
        "minuts_mixtos": minuts.height,
        "illicites": p.height,
        "posicio_relativa_illicites": float(p["rel"].mean()),
        "posicio_relativa_licites": float(q["rel"].mean()),
        "illicites_darreres": float((p["r"] == p["n"]).mean()),
        "esperat_darreres": float((1 / p["n"]).mean()),
        "illicites_primeres": float((p["r"] == 1).mean()),
        "esperat_primeres": float((1 / p["n"]).mean()),
        "z": z,
        "associada": abs(z) > LLINDAR_Z,
    }


def agrupament(t: pl.DataFrame, columna: str, valor=None) -> dict:
    """Parelles consecutives del minut amb el mateix valor de la columna (o totes dues iguals a
    valor) contra l'esperança sota una permutació aleatòria dins del minut."""
    t = t.sort("id_transaccio")
    anterior = pl.col(columna).shift(1).over("timestamp")
    iguals = pl.col(columna) == anterior
    if valor is not None:
        iguals = iguals & (pl.col(columna) == valor)
    observades = int(t.select(iguals.fill_null(False).sum()).item())
    n = t.group_by("timestamp").len().rename({"len": "n"})
    grups = t.group_by("timestamp", columna).len().rename({"len": "c"})
    if valor is not None:
        grups = grups.filter(pl.col(columna) == valor)
    e = grups.join(n, on="timestamp").select(
        (pl.col("c").cast(pl.Float64) * (pl.col("c") - 1) / pl.col("n")).sum()
    )
    esperades = float(e.item() or 0.0)
    ratio = observades / esperades if esperades > 0 else float("nan")
    return {
        "observades": observades,
        "esperades": esperades,
        "ratio": ratio,
        "agrupa": bool(esperades > 0 and ratio > LLINDAR_RATIO),
    }


def wilson(exits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = exits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    mig = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - mig, centre + mig


def flux(t: pl.DataFrame, nomes_intents: bool) -> dict:
    """Parelles (entrada, sortida) del mateix minut a través d'un compte."""
    base = t.filter(pl.col("id_intent").is_not_null()) if nomes_intents else t
    entrades = base.select(
        "timestamp",
        pl.col("id_transaccio").cast(pl.Int64).alias("id_entrada"),
        pl.col("compte_origen").alias("origen_entrada"),
        pl.col("compte_desti").alias("compte"),
        pl.col("id_intent").alias("intent_entrada"),
    )
    sortides = base.select(
        "timestamp",
        pl.col("id_transaccio").cast(pl.Int64).alias("id_sortida"),
        pl.col("compte_origen").alias("compte"),
        pl.col("compte_desti").alias("desti_sortida"),
        pl.col("id_intent").alias("intent_sortida"),
    )
    parelles = entrades.join(sortides, on=["timestamp", "compte"]).filter(
        (pl.col("id_entrada") != pl.col("id_sortida"))
        & (pl.col("desti_sortida") != pl.col("origen_entrada"))
        & (pl.col("origen_entrada") != pl.col("compte"))
    )
    if nomes_intents:
        parelles = parelles.filter(pl.col("intent_entrada") == pl.col("intent_sortida"))
    n = parelles.height
    exits = int((parelles["id_entrada"] < parelles["id_sortida"]).sum())
    baix, alt = wilson(exits, n)
    if n == 0:
        veredicte = "sense parelles"
    elif baix > 0.5:
        veredicte = "segueix el flux"
    elif alt < 0.5:
        veredicte = "va contra el flux"
    else:
        veredicte = "no es distingeix"
    return {
        "parelles": n,
        "entrada_primer": exits,
        "proporcio": exits / n if n else float("nan"),
        "interval": [baix, alt],
        "veredicte": veredicte,
    }


def diagnostic_dades(t: pl.DataFrame) -> dict:
    return {
        "ordre_global": ordre_global(t),
        "posicio": posicio(t),
        "agrupament": {
            "origen": agrupament(t, "compte_origen"),
            "desti": agrupament(t, "compte_desti"),
            "illicites": agrupament(t, "is_laundering", 1),
        },
        "flux_intents": flux(t, nomes_intents=True),
        "flux_totes": flux(t, nomes_intents=False),
    }


def linies(d: dict) -> list[str]:
    g, p, a = d["ordre_global"], d["posicio"], d["agrupament"]
    sortida = [
        "Diagnòstic de l'ordre dins del minut (criteris de D20):",
        f"  0. Files del CSV amb una marca de temps anterior a la fila precedent: "
        f"{g['files_enrere']} de {g['files']} ({g['fraccio']:.2%})",
    ]
    if p["minuts_mixtos"]:
        sortida += [
            f"  a. Posició de les il·lícites en {p['minuts_mixtos']} minuts mixtos "
            f"({p['illicites']} il·lícites): posició relativa mitjana "
            f"{p['posicio_relativa_illicites']:.3f} (lícites "
            f"{p['posicio_relativa_licites']:.3f}); darreres del minut "
            f"{p['illicites_darreres']:.3f} (esperat {p['esperat_darreres']:.3f}); primeres "
            f"{p['illicites_primeres']:.3f} (esperat {p['esperat_primeres']:.3f})",
            f"     z de Wilcoxon estratificat {p['z']:+.2f}: la posició "
            + ("està associada" if p["associada"] else "no està associada")
            + " a l'etiqueta",
        ]
    else:
        sortida.append("  a. No hi ha minuts amb transaccions il·lícites i lícites alhora.")
    for nom, text in (
        ("origen", "el mateix compte d'origen"),
        ("desti", "el mateix compte de destí"),
        ("illicites", "dues il·lícites"),
    ):
        x = a[nom]
        sortida.append(
            f"  b. Parelles consecutives amb {text}: {x['observades']} (esperades "
            f"{x['esperades']:.1f}, ràtio {x['ratio']:.2f}): "
            + ("el fitxer les agrupa" if x["agrupa"] else "no les agrupa")
        )
    fluxos = (("flux_intents", "dins dels intents"), ("flux_totes", "totes les transaccions"))
    for nom, text in fluxos:
        f = d[nom]
        if f["parelles"]:
            sortida.append(
                f"  c. Ordre del flux, {text}: {f['entrada_primer']} de {f['parelles']} parelles "
                f"amb l'entrada primer ({f['proporcio']:.3f}, interval [{f['interval'][0]:.3f}, "
                f"{f['interval'][1]:.3f}]): {f['veredicte']}"
            )
        else:
            sortida.append(f"  c. Ordre del flux, {text}: sense parelles")
    return sortida


def diagnostic(arguments: list[str]) -> int:
    """Tasca «bloc6 diagnostic-ordre»."""
    argparse.ArgumentParser(prog="bloc6 diagnostic-ordre").parse_args(arguments)
    d = diagnostic_dades(carrega())
    text = linies(d)
    for linia in text:
        registre.info(linia)
    RUTA_TXT.parent.mkdir(parents=True, exist_ok=True)
    RUTA_TXT.write_text("\n".join(text) + "\n", encoding="utf-8")
    RUTA_JSON.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    registre.info(f"Escrit: {RUTA_TXT} i {RUTA_JSON.name}")
    return 0
