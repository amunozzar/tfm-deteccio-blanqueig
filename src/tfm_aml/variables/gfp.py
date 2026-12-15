"""Bloc 6: variables del Graph Feature Preprocessor (Blanuša et al., 2024) per a l'E4b (D19).

El càlcul es fa a l'entorn auxiliar venv-gfp (Linux o WSL) amb scripts/gfp_calcula.py; aquest
mòdul en prepara l'entrada, en comprova la sortida i en fixa els noms.

  bloc6 gfp-entrada    arestes (id, comptes codificats, segons, import) i configuració a
                       data/interim/gfp
  bloc6 gfp-comprova   alineació, valors, prova de truncament i resum; uneix les dues ordenacions a
                       data/processed/variables_gfp.parquet

Noms de les variables (52): set patrons comptats en quatre caixes de mida (2, 3 a 4, 5 a 9 i 10 o
més) i sis estadístiques de l'import de les arestes de cada compte de la transacció (sortides i
entrades de l'origen i del destí). Prefix gfp_ per a l'ordre directe dins del minut (id ascendent)
i gfpi_ per a l'ordre invers (id descendent), que només fa servir la prova de sensibilitat.
"""

import argparse
import hashlib
import json
from typing import Optional

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_DADES_INTERMEDIES, RUTA_DADES_PROCESSADES, carrega_yaml

registre = missatges.obte(__name__)

CARPETA = RUTA_DADES_INTERMEDIES / "gfp"
RUTA_GFP = RUTA_DADES_PROCESSADES / "variables_gfp.parquet"
PREFIXOS = {"directe": "gfp_", "invers": "gfpi_"}
# Patró de la biblioteca: (nom en català, blocs de sortida en ordre).
PATRONS = {
    "fan": ("ventall", ("entrada", "sortida")),
    "degree": ("grau", ("entrada", "sortida")),
    "scatter-gather": ("dispersio_concentracio", ("",)),
    "temp-cycle": ("cicle_temporal", ("",)),
    "lc-cycle": ("cicle_simple", ("",)),
}
ESTADISTIQUES = {
    0: "contraparts",
    1: "transaccions",
    2: "quocient",
    3: "import_mitja",
    4: "import_suma",
    5: "import_minim",
    6: "import_maxim",
    7: "import_mediana",
    8: "import_variancia",
    9: "import_asimetria",
    10: "import_curtosi",
}
# Ordre de sortida de les estadístiques de vèrtex al preprocessador.
VERTEXS = ("origen_sortides", "origen_entrades", "desti_sortides", "desti_entrades")


def configuracio() -> dict:
    return carrega_yaml("gfp.yaml")


def signatura(c: Optional[dict] = None) -> str:
    c = configuracio() if c is None else c
    text = json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def etiqueta_caixa(caixes, i: int) -> str:
    a = int(caixes[i])
    if i == len(caixes) - 1:
        return f"{a}mes"
    b = int(caixes[i + 1]) - 1
    return str(a) if a == b else f"{a}a{b}"


def noms(c: Optional[dict] = None, prefix: str = "") -> list[str]:
    """Noms de les columnes en l'ordre de sortida del preprocessador."""
    c = configuracio() if c is None else c
    caixes = c["caixes"]
    sortida = []
    for patro in PATRONS:
        if patro not in c["patrons"]:
            continue
        nom, blocs = PATRONS[patro]
        for bloc in blocs:
            arrel = f"{nom}_{bloc}" if bloc else nom
            sortida += [f"{prefix}{arrel}_{etiqueta_caixa(caixes, i)}" for i in range(len(caixes))]
    for v in VERTEXS:
        sortida += [f"{prefix}{v}_{ESTADISTIQUES[int(e)]}" for e in c["estadistiques_vertex"]]
    return sortida


def noms_directe() -> list[str]:
    return noms(prefix=PREFIXOS["directe"])


def noms_invers() -> list[str]:
    return noms(prefix=PREFIXOS["invers"])


# Entrada


def arestes() -> pl.DataFrame:
    from tfm_aml.eda.comu import carrega_taula

    c = configuracio()
    taula = carrega_taula().select(
        "id_transaccio", "timestamp", "compte_origen", "compte_desti", c["columna_import"]
    )
    comptes = (
        pl.concat([taula["compte_origen"], taula["compte_desti"]])
        .unique()
        .sort()
        .to_frame("compte")
    )
    codis = comptes.with_row_index("codi").with_columns(pl.col("codi").cast(pl.Int64))
    inici = taula["timestamp"].min()
    return (
        taula.join(codis.rename({"compte": "compte_origen", "codi": "origen"}), on="compte_origen")
        .join(codis.rename({"compte": "compte_desti", "codi": "desti"}), on="compte_desti")
        .select(
            pl.col("id_transaccio").cast(pl.Int64),
            "origen",
            "desti",
            ((pl.col("timestamp") - inici).dt.total_seconds()).cast(pl.Int64).alias("segons"),
            pl.col(c["columna_import"]).cast(pl.Float64).alias("import"),
        )
        .sort(["segons", "id_transaccio"])
    )


def exposicio_mateix_minut(a: pl.DataFrame) -> dict:
    """Quantes arestes comparteixen un compte amb una aresta anterior del mateix minut (en l'ordre
    directe): són les que el preprocessador veu i les variables del Bloc 4 no."""
    a = a.sort(["segons", "id_transaccio"])
    llarga = pl.concat(
        [
            a.select("id_transaccio", "segons", pl.col("origen").alias("compte")),
            a.select("id_transaccio", "segons", pl.col("desti").alias("compte")),
        ]
    )
    previes = llarga.with_columns(
        pl.col("id_transaccio").min().over(["segons", "compte"]).alias("primera")
    ).filter(pl.col("id_transaccio") > pl.col("primera"))
    exposades = previes["id_transaccio"].n_unique()
    return {"arestes": a.height, "exposades": int(exposades), "fraccio": exposades / a.height}


def entrada(arguments: list[str]) -> int:
    """Tasca «bloc6 gfp-entrada»."""
    argparse.ArgumentParser(prog="bloc6 gfp-entrada").parse_args(arguments)
    c = configuracio()
    a = arestes()
    CARPETA.mkdir(parents=True, exist_ok=True)
    a.write_parquet(CARPETA / "arestes.parquet")
    (CARPETA / "configuracio.json").write_text(
        json.dumps(
            {**c, "noms": noms(c), "prefix": PREFIXOS, "signatura": signatura(c)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    e = exposicio_mateix_minut(a)
    registre.info(
        f"Arestes: {a.height}, comptes: {int(max(a['origen'].max(), a['desti'].max())) + 1}, "
        f"{len(noms(c))} variables, finestra {c['finestra_segons']} s, signatura "
        f"{signatura(c)[:12]}"
    )
    registre.info(
        f"Arestes que comparteixen un compte amb una aresta anterior del mateix minut: "
        f"{e['exposades']} ({e['fraccio']:.2%})"
    )
    registre.info(f"Escrit: {CARPETA}")
    return 0


# Comprovació


def comprova_ordre(ordre: str, ids: pl.Series, c: dict) -> pl.DataFrame:
    ruta = RUTA_DADES_PROCESSADES / f"variables_gfp_{ordre}.parquet"
    resum_ruta = CARPETA / f"resum_{ordre}.json"
    if not ruta.exists() or not resum_ruta.exists():
        raise SystemExit(
            f"Falta {ruta.name}: executa abans a WSL «~/venv-gfp/bin/python scripts/gfp_calcula.py "
            f"--ordre {ordre}»."
        )
    resum = json.loads(resum_ruta.read_text(encoding="utf-8"))
    if resum["signatura_configuracio"] != signatura(c):
        raise SystemExit(f"{ruta.name} es va calcular amb una altra configuració.")
    if any(t["diferencia"] != 0.0 for t in resum["truncaments"]):
        raise SystemExit(f"{ruta.name}: la prova de truncament no és exacta.")
    t = pl.read_parquet(ruta)
    esperats = ["id_transaccio", *noms(c, PREFIXOS[ordre])]
    if t.columns != esperats:
        raise SystemExit(f"{ruta.name}: les columnes no són les esperades.")
    if not t["id_transaccio"].cast(pl.Int64).equals(ids.cast(pl.Int64)):
        raise SystemExit(f"{ruta.name}: les transaccions no són les de la taula.")
    valors = t.drop("id_transaccio").to_numpy()
    if not np.isfinite(valors).all():
        raise SystemExit(f"{ruta.name}: hi ha valors no finits.")
    truncs = ", ".join(
        f"{x['arestes']} ({x['arestes_del_darrer_minut']} del darrer minut)"
        for x in resum["truncaments"]
    )
    registre.info(
        f"Ordre {ordre}: {t.height} transaccions, {t.width - 1} variables, "
        f"{resum['segons']:.0f} s; "
        f"truncaments exactes a {truncs}; versions {resum['versions']}"
    )
    return t


def comprova(arguments: list[str]) -> int:
    """Tasca «bloc6 gfp-comprova»."""
    from tfm_aml.eda.comu import carrega_taula

    argparse.ArgumentParser(prog="bloc6 gfp-comprova").parse_args(arguments)
    c = configuracio()
    ids = carrega_taula().select("id_transaccio").sort("id_transaccio")["id_transaccio"]
    directe = comprova_ordre("directe", ids, c)
    invers = comprova_ordre("invers", ids, c)
    unida = directe.hstack(invers.drop("id_transaccio"))
    unida.write_parquet(RUTA_GFP)
    d = directe.drop("id_transaccio")
    nuls = [n for n in d.columns if d[n].max() == d[n].min()]
    iguals = sum(
        bool((directe[a] == invers[b]).all())
        for a, b in zip(noms(c, PREFIXOS["directe"]), noms(c, PREFIXOS["invers"]), strict=True)
    )
    diferents = (
        (directe.drop("id_transaccio").to_numpy() != invers.drop("id_transaccio").to_numpy())
        .any(axis=1)
        .mean()
    )
    registre.info(f"Variables constants (sense informació): {len(nuls)} {nuls}")
    registre.info(
        f"Ordre directe contra invers: {iguals} de {len(d.columns)} variables idèntiques; "
        f"{diferents:.2%} de les transaccions tenen alguna variable diferent"
    )
    registre.info(f"Escrit: {RUTA_GFP}")
    return 0
