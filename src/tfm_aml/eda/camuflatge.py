"""Bloc 2, C5b: camuflatge, aïllament dels subgrafs il·lícits i cribratge de dreceres.

Només fa servir l'entrenament. El cribratge busca variables univariants que separin massa bé
les classes (dreceres del simulador) abans de construir les variables del Bloc 4.
"""

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score, roc_auc_score

from tfm_aml.eda.comu import (
    carrega_taula,
    desa_csv,
    desa_json,
    entrenament,
    informa,
    n_decimals,
    taula_comptes,
)

SECCIO = "camuflatge"
INTERVAL_SENSE_ANTERIOR = 10_000_000
QUANTILS_CAMUFLATGE = [0.1, 0.25, 0.5, 0.75, 0.9]


def camuflatge(transaccions: pl.DataFrame, comptes: pl.DataFrame) -> dict:
    """Quina part de l'activitat dels comptes implicats és lícita."""
    implicats = comptes.filter(pl.col("implicat"))
    fraccio = implicats["fraccio_illicites"].to_numpy()
    llista = implicats["compte"].to_list()
    incidents = transaccions.filter(
        pl.any_horizontal(
            pl.col("compte_origen").is_in(llista), pl.col("compte_desti").is_in(llista)
        )
    )
    return {
        "n_implicats": implicats.height,
        "quantils_fraccio_illicites": {
            str(q): float(np.quantile(fraccio, q)) for q in QUANTILS_CAMUFLATGE
        },
        "quota_comptes_totes_illicites": float((fraccio >= 1.0).mean()),
        "quota_comptes_majoria_licites": float((fraccio < 0.5).mean()),
        "transaccions_incidents_implicats": incidents.height,
        "quota_illicites_incidents": float(incidents["is_laundering"].mean()),
    }


def components(origens, destins, nodes: int, pes=None) -> np.ndarray:
    """Etiqueta de component feblement connex de cada node."""
    pes = np.ones(len(origens), dtype=np.float32) if pes is None else pes
    matriu = coo_matrix((pes, (origens, destins)), shape=(nodes, nodes)).tocsr()
    _, etiquetes = connected_components(matriu, directed=True, connection="weak")
    return etiquetes


def aillament(transaccions: pl.DataFrame) -> dict:
    """Mida dels subgrafs que formen només les arestes il·lícites i on queden dins del graf."""
    nodes = pl.DataFrame(
        {
            "compte": pl.concat(
                [transaccions["compte_origen"], transaccions["compte_desti"]]
            ).unique()
        }
    ).with_row_index("i")
    arestes = (
        transaccions.select("compte_origen", "compte_desti", "is_laundering")
        .join(
            nodes.rename({"compte": "compte_origen", "i": "i_origen"}),
            on="compte_origen",
            how="left",
        )
        .join(
            nodes.rename({"compte": "compte_desti", "i": "i_desti"}), on="compte_desti", how="left"
        )
    )
    i = arestes["i_origen"].to_numpy().astype(np.int64)
    j = arestes["i_desti"].to_numpy().astype(np.int64)
    illicita = arestes["is_laundering"].to_numpy() == 1
    n = nodes.height
    pes = np.ones(len(i), dtype=np.float32)
    totes = components(i, j, n, pes)
    mides = np.bincount(totes)
    gegant = int(np.argmax(mides))
    nomes_illicites = components(i[illicita], j[illicita], n, pes[illicita])
    tocats = np.unique(np.concatenate([i[illicita], j[illicita]]))
    mides_illicites = np.bincount(nomes_illicites[tocats])
    mides_illicites = mides_illicites[mides_illicites > 0]
    intents = transaccions.filter(pl.col("id_intent").is_not_null())["id_intent"].n_unique()
    return {
        "n_nodes": int(n),
        "n_arestes": int(len(i)),
        "quota_nodes_component_gegant": float(mides.max() / n),
        "n_components_illicits": int(len(mides_illicites)),
        "mida_component_illicit_p50": float(np.median(mides_illicites)),
        "mida_component_illicit_p95": float(np.quantile(mides_illicites, 0.95)),
        "mida_component_illicit_maxima": int(mides_illicites.max()),
        "quota_nodes_illicits_component_gegant": float((totes[tocats] == gegant).mean()),
        "n_intents_entrenament": int(intents),
    }


def estadistics_grup(fila: dict, y: np.ndarray, grup: np.ndarray, prevalenca: float) -> None:
    """Afegeix la mida, el lift i la quota de positius del grup d'un indicador binari.

    L'AP d'un indicador rar es dilueix (AP = R · P_grup + (1 - R) · prevalença), per això
    s'avalua el lift del grup i no l'AP.
    """
    n_grup = int(grup.sum())
    if not n_grup:
        return
    positius_grup = int(y[grup].sum())
    fila["n_grup"] = n_grup
    fila["lift_grup"] = (positius_grup / n_grup) / prevalenca
    fila["quota_positius_grup"] = positius_grup / int(np.sum(y))


def decideix_marca(fila: dict, prevalenca: float) -> str:
    """Marca d'una variable del cribratge a partir de les seves xifres.

    Un indicador binari és una drecera si concentra la meitat dels positius amb un lift de 5 o
    més, una exclusió estructural si no té cap positiu tot i tenir-ne 15 d'esperats, i una
    variable enriquida si té un lift de 3 o més i almenys el 5 % dels positius. Qualsevol
    variable amb una AUC simètrica superior a 0.90 també és una drecera.
    """
    marca = ""
    if fila["binaria"] and fila["n_grup"]:
        lift, quota = fila["lift_grup"], fila["quota_positius_grup"]
        if lift >= 5 and quota >= 0.5:
            marca = "drecera"
        elif lift == 0 and fila["n_grup"] * prevalenca >= 15:
            marca = "exclusio_estructural"
        elif lift >= 3 and quota >= 0.05:
            marca = "enriquida"
    if not marca and fila["auc_simetrica"] > 0.90:
        marca = "drecera"
    return marca


def cribratge(y: np.ndarray, variables: dict[str, np.ndarray]) -> pl.DataFrame:
    """Cribratge univariant de dreceres: AUC simètrica, AP i, per als binaris, lift del grup."""
    prevalenca = float(np.mean(y))
    files = []
    for nom, valors in variables.items():
        x = np.asarray(valors, dtype=float)
        auc = roc_auc_score(y, x)
        ap = max(average_precision_score(y, x), average_precision_score(y, -x))
        binaria = bool(np.isin(x, (0.0, 1.0)).all())
        fila = {
            "variable": nom,
            "auc_simetrica": max(auc, 1 - auc),
            "ap": ap,
            "lift_ap": ap / prevalenca,
            "binaria": binaria,
            "n_grup": None,
            "lift_grup": None,
            "quota_positius_grup": None,
            "marca": "",
        }
        if binaria:
            estadistics_grup(fila, y, x == 1.0, prevalenca)
        fila["marca"] = decideix_marca(fila, prevalenca)
        files.append(fila)
    return pl.DataFrame(files, infer_schema_length=None).sort(
        ["lift_grup", "variable"], descending=[True, False], nulls_last=True
    )


def variables_cribratge(transaccions: pl.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    ordenades = transaccions.sort("compte_origen", "id_transaccio").with_columns(
        pl.col("timestamp")
        .diff()
        .over("compte_origen")
        .dt.total_minutes()
        .fill_null(INTERVAL_SENSE_ANTERIOR)
        .alias("interval_min")
    )
    variables = {
        "log_import": ordenades["log_import"].to_numpy(),
        "hora": ordenades["hora"].to_numpy(),
        "dia_setmana": ordenades["dia_setmana"].to_numpy(),
        "moneda_diferent": ordenades["moneda_diferent"].cast(pl.Int8).to_numpy(),
        "mateix_banc": ordenades["mateix_banc"].cast(pl.Int8).to_numpy(),
        "autobucle": ordenades["autobucle"].cast(pl.Int8).to_numpy(),
        "n_decimals": n_decimals(ordenades["amount_paid"].to_numpy()),
        "interval_origen_min": ordenades["interval_min"].to_numpy(),
    }
    for valor in sorted(ordenades["payment_format"].unique().to_list()):
        indicador = (ordenades["payment_format"] == valor).cast(pl.Int8).to_numpy()
        variables[f"payment_format={valor}"] = indicador
    for valor in sorted(ordenades["payment_currency"].unique().to_list()):
        indicador = (ordenades["payment_currency"] == valor).cast(pl.Int8).to_numpy()
        variables[f"payment_currency={valor}"] = indicador
    return ordenades["is_laundering"].to_numpy(), variables


def calcula(taula: pl.DataFrame) -> None:
    """Calcula i desa totes les taules de C5b."""
    transaccions = entrenament(taula)
    resultat_camuflatge = camuflatge(transaccions, taula_comptes(transaccions))
    desa_json(resultat_camuflatge, SECCIO, "camuflatge.json")
    resultat_aillament = aillament(transaccions)
    desa_json(resultat_aillament, SECCIO, "aillament.json")
    y, variables = variables_cribratge(transaccions)
    taula_cribratge = cribratge(y, variables)
    desa_csv(taula_cribratge, SECCIO, "cribratge_dreceres.csv")
    marcades = taula_cribratge.filter(pl.col("marca") != "")
    informa(
        f"C5b camuflatge: {resultat_camuflatge['quota_comptes_majoria_licites']:.4f} dels comptes "
        f"implicats tenen majoria de transaccions lícites; "
        f"{resultat_aillament['n_components_illicits']} subgrafs il·lícits; "
        f"variables marcades al cribratge: {marcades.height}"
    )


def camuflatge_tasca(arguments: list[str]) -> int:
    """Tasca «bloc2 camuflatge»."""
    calcula(carrega_taula())
    return 0
