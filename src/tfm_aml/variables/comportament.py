"""Bloc 4a: grup 2, comportament recent de cada compte.

Definició única per a l'entrenament i el servei. Per a una transacció de l'instant t, cada variable
només depèn dels esdeveniments del compte amb marca de temps estrictament anterior a t (finestra
[t - W, t), tancada per l'esquerra). La marca de temps té resolució de minut i dins del minut no
hi ha ordre, de manera que les transaccions del mateix minut no es veuen entre elles.

Taula d'esdeveniments: dues files per transacció (sortida del compte d'origen i entrada del compte
de destí). Abans de cap agregat, comprova_alineacio verifica que el compte i la marca de temps de
cada esdeveniment quadren amb la seva transacció. Els imports se sumen en cèntims enters perquè
les sumes mòbils siguin exactes i no depenguin de l'ordre de les operacions.
"""

import warnings

import polars as pl

# Finestres candidates i la seva durada en hores (l'experiment de finestres en tria dues o tres).
HORES_FINESTRA = {"1h": 1, "6h": 6, "24h": 24, "72h": 72, "7d": 168}
# Estadístic, columna de la taula d'esdeveniments que se suma i si és un import.
ESTADISTICS = {
    "sortides": ("es_sortida", False),
    "entrades": ("es_entrada", False),
    "import_sortides": ("centims_sortida", True),
    "import_entrades": ("centims_entrada", True),
    "contraparts_noves": ("es_nova", False),
}
ROLS = {"origen": 0, "desti": 1}
COLUMNES_ENTRADA = [
    "id_transaccio",
    "timestamp",
    "compte_origen",
    "compte_desti",
    "import_pagat_usd",
    "import_rebut_usd",
]
SENSE_FINESTRA = ["recencia"]
ETIQUETES_ESTADISTIC = {
    "sortides": "Sortides",
    "entrades": "Entrades",
    "import_sortides": "Import sortint (log10)",
    "import_entrades": "Import entrant (log10)",
    "contraparts_noves": "Contraparts noves",
    "recencia": "Temps des de l'activitat anterior (log10 s)",
}


def noms_estadistics(finestres) -> list[str]:
    """Estadístics de cada finestra, en l'ordre de les finestres, i la recència al final."""
    return [f"{e}_{f}" for f in finestres for e in ESTADISTICS] + SENSE_FINESTRA


def noms_variables(finestres) -> list[str]:
    """Noms de les variables del grup 2: primer les del compte d'origen i després les del destí."""
    return [f"g2_{rol}_{nom}" for rol in ROLS for nom in noms_estadistics(finestres)]


def esdeveniments(taula: pl.DataFrame) -> pl.DataFrame:
    """Dues files per transacció, ordenades per (timestamp, id_transaccio, rol)."""
    centims_sortida = (pl.col("import_pagat_usd") * 100.0).round().cast(pl.Int64)
    centims_entrada = (pl.col("import_rebut_usd") * 100.0).round().cast(pl.Int64)
    zero = pl.lit(0, dtype=pl.Int64)
    sortides = taula.select(
        "id_transaccio",
        "timestamp",
        pl.col("compte_origen").alias("compte"),
        pl.col("compte_desti").alias("contrapart"),
        pl.lit(0, dtype=pl.Int8).alias("rol"),
        pl.lit(1, dtype=pl.Int32).alias("es_sortida"),
        pl.lit(0, dtype=pl.Int32).alias("es_entrada"),
        centims_sortida.alias("centims_sortida"),
        zero.alias("centims_entrada"),
    )
    entrades = taula.select(
        "id_transaccio",
        "timestamp",
        pl.col("compte_desti").alias("compte"),
        pl.col("compte_origen").alias("contrapart"),
        pl.lit(1, dtype=pl.Int8).alias("rol"),
        pl.lit(0, dtype=pl.Int32).alias("es_sortida"),
        pl.lit(1, dtype=pl.Int32).alias("es_entrada"),
        zero.alias("centims_sortida"),
        centims_entrada.alias("centims_entrada"),
    )
    return pl.concat([sortides, entrades]).sort(["timestamp", "id_transaccio", "rol"])


def comprova_alineacio(esdeveniments_: pl.DataFrame, taula: pl.DataFrame) -> None:
    """Atura el càlcul (AssertionError) si els esdeveniments no quadren amb les transaccions."""
    n = taula.height
    if taula["id_transaccio"].n_unique() != n:
        raise AssertionError("Hi ha identificadors de transacció repetits.")
    if esdeveniments_.height != 2 * n:
        raise AssertionError(
            f"S'esperaven {2 * n} esdeveniments i n'hi ha {esdeveniments_.height}."
        )
    for codi in ROLS.values():
        part = esdeveniments_.filter(pl.col("rol") == codi)
        if part.height != n or part["id_transaccio"].n_unique() != n:
            raise AssertionError(f"El rol {codi} no té exactament un esdeveniment per transacció.")
    if not esdeveniments_["timestamp"].is_sorted():
        raise AssertionError("Els esdeveniments no estan ordenats per temps.")
    comprovacio = esdeveniments_.join(
        taula.select(
            "id_transaccio",
            pl.col("timestamp").alias("timestamp_transaccio"),
            "compte_origen",
            "compte_desti",
        ),
        on="id_transaccio",
        how="left",
    )
    if comprovacio["compte_origen"].null_count() > 0:
        raise AssertionError("Hi ha esdeveniments sense transacció.")
    if (comprovacio["timestamp"] != comprovacio["timestamp_transaccio"]).sum() > 0:
        raise AssertionError("La marca de temps d'un esdeveniment no és la de la seva transacció.")
    compte_correcte = (
        pl.when(pl.col("rol") == 0)
        .then(pl.col("compte") == pl.col("compte_origen"))
        .otherwise(pl.col("compte") == pl.col("compte_desti"))
    )
    if int((~comprovacio.select(compte_correcte.alias("ok"))["ok"]).sum()) > 0:
        raise AssertionError("El compte d'un esdeveniment no és l'origen ni el destí correctes.")


def comportament(taula: pl.DataFrame, finestres=("1h", "24h")) -> pl.DataFrame:
    """id_transaccio i les variables del compte d'origen i del de destí per a cada finestra."""
    entrada = taula.select(COLUMNES_ENTRADA)
    taula_esdeveniments = esdeveniments(entrada)
    comprova_alineacio(taula_esdeveniments, entrada)
    # Contrapart nova: primer instant en què el compte i la contrapart interactuen (en qualsevol
    # sentit). Tots els esdeveniments d'aquell primer minut compten com a nous.
    primer = pl.col("timestamp").min().over(["compte", "contrapart"])
    taula_esdeveniments = taula_esdeveniments.with_columns(
        (pl.col("timestamp") == primer).cast(pl.Int32).alias("es_nova")
    )
    expressions = []
    for finestra in finestres:
        durada = f"{HORES_FINESTRA[finestra]}h"
        for estadistic, (columna, es_import) in ESTADISTICS.items():
            suma = (
                pl.col(columna)
                .rolling_sum_by("timestamp", durada, closed="left")
                .over("compte")
                .fill_null(0)
            )
            if es_import:
                suma = (suma.cast(pl.Float64) / 100.0 + 1.0).log10()
            expressions.append(suma.cast(pl.Float32).alias(f"{estadistic}_{finestra}"))
    taula_esdeveniments = taula_esdeveniments.with_columns(expressions)
    # Recència: segons des de l'esdeveniment anterior del compte (en qualsevol rol) amb marca de
    # temps estrictament anterior; NaN si el compte no té cap activitat anterior.
    anteriors = (
        taula_esdeveniments.select("compte", "timestamp")
        .unique()
        .sort("timestamp")
        .with_columns(pl.col("timestamp").alias("timestamp_anterior"))
    )
    with warnings.catch_warnings():
        # L'ordre per temps ja s'ha comprovat a comprova_alineacio i a «anteriors».
        warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
        taula_esdeveniments = taula_esdeveniments.join_asof(
            anteriors,
            on="timestamp",
            by="compte",
            strategy="backward",
            allow_exact_matches=False,
        )
    segons = (pl.col("timestamp") - pl.col("timestamp_anterior")).dt.total_microseconds() / 1e6
    taula_esdeveniments = taula_esdeveniments.with_columns(
        (segons + 1.0).log10().fill_null(float("nan")).cast(pl.Float32).alias("recencia")
    )
    noms = noms_estadistics(finestres)
    parts = [
        taula_esdeveniments.filter(pl.col("rol") == codi).select(
            "id_transaccio", *[pl.col(n).alias(f"g2_{rol}_{n}") for n in noms]
        )
        for rol, codi in ROLS.items()
    ]
    resultat = parts[0].join(parts[1], on="id_transaccio", how="inner").sort("id_transaccio")
    if resultat.height != taula.height:
        raise AssertionError(
            "El nombre de files de les variables no coincideix amb les transaccions."
        )
    return resultat
