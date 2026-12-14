"""Bloc 4a: matriu final de variables (grups 1, 2 i 3).

Una sola definició per a l'entrenament i el servei: construeix() concatena les variables de la
pròpia transacció (grup 1), les de comportament (grup 2, amb les finestres de
configs/variables.yaml) i les del graf (grup 3, finestra de 24 h per D8). Cap funció llegeix
etiquetes: l'única entrada permesa són les columnes de COLUMNES_ENTRADA.

NaN: només en tenen les variables de recència (sense cap esdeveniment anterior no hi ha temps per
mesurar). XGBoost tracta el NaN com a valor mancant de manera nativa; la resta de variables no en
tenen.
"""

import time

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.protocol import hora, protocol_congelat
from tfm_aml.configuracio import RUTA_DADES_PROCESSADES
from tfm_aml.registre import assegura_registrada
from tfm_aml.variables import comportament, especificacio, families, graf, transaccionals
from tfm_aml.variables.finestres import RUTA_VARIABLES, comprova_origen

registre = missatges.obte(__name__)

RUTA_MATRIU = RUTA_DADES_PROCESSADES / "variables_f.parquet"
COLUMNES_ENTRADA = sorted(
    set(transaccionals.COLUMNES_ENTRADA)
    .union(comportament.COLUMNES_ENTRADA)
    .union(graf.COLUMNES_ENTRADA)
)
NAN_PERMES = (
    "g2_origen_recencia",
    "g2_desti_recencia",
    "g3_parella_recencia",
    "g3_inversa_recencia",
)


def columnes_variables(finestres, hores=graf.HORES_GRAF) -> list[str]:
    columnes = (
        list(transaccionals.GRUP1)
        + comportament.noms_variables(tuple(finestres))
        + graf.noms_variables(hores)
    )
    if len(set(columnes)) != len(columnes):
        raise AssertionError("Hi ha noms de variable repetits entre grups.")
    return columnes


def construeix(taula: pl.DataFrame, finestres, hores=graf.HORES_GRAF, tope=graf.TOPE):
    """id_transaccio i totes les variables (Float32), ordenat per id_transaccio."""
    columnes = columnes_variables(finestres, hores)
    taula = taula.select(COLUMNES_ENTRADA)
    grup1 = transaccionals.transaccionals(taula)
    grup2 = comportament.comportament(taula, tuple(finestres))
    grup3 = graf.calcula_graf(taula, hores, tope)
    matriu = grup1.join(grup2, on="id_transaccio", how="inner").join(
        grup3, on="id_transaccio", how="inner"
    )
    if matriu.height != taula.height:
        raise AssertionError("El nombre de files de la matriu no coincideix amb les transaccions.")
    return matriu.select("id_transaccio", *[pl.col(c).cast(pl.Float32) for c in columnes]).sort(
        "id_transaccio"
    )


def comprova_matriu(matriu: pl.DataFrame, n_files: int) -> list[str]:
    """Llista de problemes (buida si la matriu és vàlida)."""
    problemes = []
    if matriu.height != n_files:
        problemes.append(f"{matriu.height} files en lloc de {n_files}")
    if matriu["id_transaccio"].n_unique() != matriu.height:
        problemes.append("identificadors de transacció repetits")
    for c in matriu.columns:
        if c == "id_transaccio":
            continue
        x = matriu[c].to_numpy()
        if matriu[c].null_count() > 0:
            problemes.append(f"{c}: valors nuls")
        if np.isinf(x).any():
            problemes.append(f"{c}: valors infinits")
        if np.isnan(x).any() and c not in NAN_PERMES:
            problemes.append(f"{c}: NaN no esperats")
    return problemes


def carrega_entrada() -> pl.DataFrame:
    from tfm_aml.eda.comu import carrega_taula

    taula = carrega_taula().select(COLUMNES_ENTRADA).sort("id_transaccio")
    if taula["id_transaccio"].n_unique() != taula.height:
        raise SystemExit("Hi ha identificadors de transacció repetits a la taula d'entrada.")
    return taula


def matriu(arguments: list[str]) -> int:
    """Tasca «bloc4 matriu»: escriu la matriu de variables i completa l'especificació."""
    assegura_registrada("D7")
    assegura_registrada(graf.DECISIO)
    protocol = protocol_congelat()
    finestres = especificacio.finestres()
    taula = carrega_entrada()
    comprova_origen(taula, hora(protocol["plecs"]["origen"]))
    inici = time.perf_counter()
    resultat = construeix(taula, finestres)
    segons = time.perf_counter() - inici
    problemes = comprova_matriu(resultat, taula.height)
    if problemes:
        raise SystemExit("MATRIU NO VÀLIDA: " + "; ".join(problemes))
    columnes = [c for c in resultat.columns if c != "id_transaccio"]
    grups = families.comprova_particio(columnes)
    RUTA_MATRIU.parent.mkdir(parents=True, exist_ok=True)
    resultat.write_parquet(RUTA_MATRIU)
    RUTA_VARIABLES.mkdir(parents=True, exist_ok=True)
    taula_families = families.taula_families(columnes)
    taula_families.write_csv(RUTA_VARIABLES / "families.csv")
    especificacio.afegeix_seccions(
        {
            "estat": "matriu_construida",
            "grup3": {
                "decisio": graf.DECISIO,
                "finestra": graf.etiqueta_finestra(graf.HORES_GRAF),
                "tope": graf.TOPE,
                "finestra_historial_parella": "il·limitada",
                "hores_historia": graf.HORES_GRAF,
                "variables": graf.noms_variables(graf.HORES_GRAF),
            },
            "families": grups,
            "matriu": {
                "fitxer": "data/processed/variables_f.parquet",
                "files": resultat.height,
                "variables": len(columnes),
                "tipus": "float32",
                "nan_permes": list(NAN_PERMES),
                "columnes": columnes,
            },
        }
    )
    registre.info(f"Matriu: {resultat.height} files i {len(columnes)} variables en {segons:.0f} s")
    for grup, n in taula_families.group_by("grup").len().sort("grup").iter_rows():
        registre.info(f"  {grup}: {n} variables")
    registre.info(f"Famílies: {len(grups)} (cada variable en una sola)")
    for c in NAN_PERMES:
        registre.info(
            f"  Fracció de NaN a {c}: {float(np.isnan(resultat[c].to_numpy()).mean()):.4f}"
        )
    registre.info(
        f"Escrit: {RUTA_MATRIU}, {RUTA_VARIABLES / 'families.csv'} i configs/variables.yaml"
    )
    return 0
