"""Bloc 2, C4: comptes i xarxa, només amb l'entrenament.

Descriu la distribució de graus i compara els comptes implicats en algun blanqueig amb els
normals. La mida de l'efecte segueix els llindars de Vargha i Delaney (2000) sobre l'AUC.
"""

import polars as pl

from tfm_aml.eda.comu import (
    carrega_taula,
    desa_csv,
    desa_json,
    entrenament,
    fila_efecte,
    informa,
    taula_comptes,
)

SECCIO = "xarxa"
VARIABLES = [
    "n_sortints",
    "n_entrants",
    "n_contraparts_sortints",
    "n_contraparts_entrants",
    "suma_sortints",
    "suma_entrants",
    "rao_entrada_sortida",
]
GRAUS = ["n_sortints", "n_entrants", "n_contraparts_sortints", "n_contraparts_entrants"]


def resum_graus(comptes: pl.DataFrame) -> dict:
    resum = {}
    for columna in GRAUS:
        serie = comptes[columna]
        resum[columna] = {
            "mitjana": float(serie.mean()),
            "p50": float(serie.median()),
            "p99": float(serie.quantile(0.99)),
            "maxim": int(serie.max()),
            "quota_zero": float((serie == 0).mean()),
        }
    k = max(int(0.01 * comptes.height), 1)
    top = comptes.sort("n_sortints", descending=True).head(k)["n_sortints"].sum()
    resum["quota_top1_transaccions_sortints"] = float(top / comptes["n_sortints"].sum())
    return resum


def mida_efecte(auc: pl.Expr) -> pl.Expr:
    """Categoria de Vargha i Delaney (2000) a partir de l'AUC simètrica."""
    simetrica = pl.max_horizontal(auc, 1 - auc)
    return (
        pl.when(simetrica >= 0.71)
        .then(pl.lit("gran"))
        .when(simetrica >= 0.64)
        .then(pl.lit("mitja"))
        .when(simetrica >= 0.56)
        .then(pl.lit("petit"))
        .otherwise(pl.lit("negligible"))
    )


def implicats_vs_normals(comptes: pl.DataFrame) -> pl.DataFrame:
    implicat = comptes["implicat"].cast(pl.Int8).to_numpy()
    files = [fila_efecte(v, comptes[v].cast(pl.Float64).to_numpy(), implicat) for v in VARIABLES]
    efectes = pl.DataFrame([f for f in files if f is not None])
    return efectes.with_columns(mida_efecte(pl.col("auc")).alias("mida_efecte"))


def distribucio_graus(comptes: pl.DataFrame) -> pl.DataFrame:
    """Nombre de comptes amb cada grau, per a les figures (tots, implicats i normals)."""
    grups = {
        "tots": comptes,
        "implicats": comptes.filter(pl.col("implicat")),
        "normals": comptes.filter(~pl.col("implicat")),
    }
    blocs = []
    for nom, grup in grups.items():
        for variable in ["n_sortints", "n_entrants"]:
            bloc = (
                grup.group_by(variable)
                .agg(pl.len().alias("n_comptes"))
                .select(
                    pl.lit(nom).alias("grup"),
                    pl.lit(variable).alias("variable"),
                    pl.col(variable).cast(pl.Int64).alias("grau"),
                    pl.col("n_comptes").cast(pl.Int64),
                )
                .sort("grau")
            )
            blocs.append(bloc)
    return pl.concat(blocs)


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C4."""
    comptes = taula_comptes(entrenament(taula))
    graus = resum_graus(comptes)
    desa_json(graus, SECCIO, "resum_graus.json")
    efectes = implicats_vs_normals(comptes)
    desa_csv(efectes, SECCIO, "implicats_vs_normals.csv")
    desa_csv(distribucio_graus(comptes), SECCIO, "distribucio_graus.csv")
    informa(
        f"C4 xarxa: {comptes.height} comptes a l'entrenament, "
        f"{int(comptes['implicat'].sum())} implicats; el 1 % amb més sortides fa "
        f"{graus['quota_top1_transaccions_sortints']:.4f} de les transaccions sortints"
    )


def xarxa(arguments: list[str]) -> int:
    """Tasca «bloc2 xarxa»."""
    calcula(carrega_taula())
    return 0
