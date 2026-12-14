"""Bloc 4a: famílies de variables, per agrupar les explicacions de SHAP més endavant.

Cada variable pertany a una sola família. Les variables d'una mateixa família mesuren la mateixa
idea amb finestres diferents (per exemple, les sortides del compte d'origen en una hora, sis hores
i un dia) i estan molt correlacionades: repartir l'atribució entre elles és arbitrari i inestable,
de manera que s'informa per família (suma dels valors de Shapley del grup). La família no depèn
de la finestra: afegir o canviar finestres no canvia la taula de famílies.
"""

import polars as pl

from tfm_aml.variables.comportament import HORES_FINESTRA
from tfm_aml.variables.transaccionals import GRUP1

# Nom: (grup, descripció). L'ordre d'aquest diccionari és l'ordre en què s'informen.
FAMILIES = {
    "g1_import": (
        "Grup 1",
        "magnitud de la transacció: import, import rodó i diferència entre l'import pagat "
        "i el rebut",
    ),
    "g1_canal_moneda": ("Grup 1", "format de pagament i monedes (inclou si hi ha canvi de moneda)"),
    "g1_relacio_comptes": ("Grup 1", "relació entre els dos comptes: mateix banc i autobucle"),
    "g1_hora": ("Grup 1", "hora del dia, en codificació circular"),
    "g2_origen_volum": ("Grup 2", "nombre de sortides i d'entrades recents del compte d'origen"),
    "g2_origen_import": ("Grup 2", "imports moguts recentment pel compte d'origen"),
    "g2_origen_novetat": ("Grup 2", "contraparts noves recents del compte d'origen"),
    "g2_origen_recencia": ("Grup 2", "temps des de l'activitat anterior del compte d'origen"),
    "g2_desti_volum": ("Grup 2", "nombre de sortides i d'entrades recents del compte de destí"),
    "g2_desti_import": ("Grup 2", "imports moguts recentment pel compte de destí"),
    "g2_desti_novetat": ("Grup 2", "contraparts noves recents del compte de destí"),
    "g2_desti_recencia": ("Grup 2", "temps des de l'activitat anterior del compte de destí"),
    "g3_parella": ("Grup 3", "historial de la parella d'origen i destí (nombre i recència)"),
    "g3_reciprocitat": ("Grup 3", "historial de la parella inversa (nombre i recència)"),
    "g3_cicles": ("Grup 3", "cicles temporals de longitud 2 i 3 que tanca la transacció"),
    "g3_abanics": ("Grup 3", "abanics d'entrada i de sortida a dos salts"),
}
FAMILIA_GRUP1 = {
    "g1_log_import": "g1_import",
    "g1_import_rodo": "g1_import",
    "g1_log_diferencia_import": "g1_import",
    "g1_format": "g1_canal_moneda",
    "g1_moneda_pagada": "g1_canal_moneda",
    "g1_moneda_diferent": "g1_canal_moneda",
    "g1_mateix_banc": "g1_relacio_comptes",
    "g1_autobucle": "g1_relacio_comptes",
    "g1_hora_sin": "g1_hora",
    "g1_hora_cos": "g1_hora",
}
FAMILIA_ESTADISTIC = {
    "sortides": "volum",
    "entrades": "volum",
    "import_sortides": "import",
    "import_entrades": "import",
    "contraparts_noves": "novetat",
    "recencia": "recencia",
}
FAMILIA_GRAF = {
    "parella_n": "parella",
    "parella_recencia": "parella",
    "inversa_n": "reciprocitat",
    "inversa_recencia": "reciprocitat",
    "cicles2": "cicles",
    "cicles3": "cicles",
    "abanic_sortida2": "abanics",
    "abanic_entrada2": "abanics",
}
# Les altres variables dels grups 2 i 3 porten sempre el sufix de finestra.
SENSE_FINESTRA = ("recencia", "parella_n", "parella_recencia", "inversa_n", "inversa_recencia")


def separa_finestra(nom: str) -> tuple[str, str]:
    """Nom sense el sufix de finestra i la finestra (o un text buit)."""
    for finestra in HORES_FINESTRA:
        if nom.endswith("_" + finestra):
            return nom[: -len(finestra) - 1], finestra
    return nom, ""


def parts(nom: str) -> tuple[str, str, str]:
    """(prefix de família, nom base, finestra) d'una variable dels grups 2 i 3."""
    for rol in ("origen", "desti"):
        prefix = f"g2_{rol}_"
        if nom.startswith(prefix):
            return f"g2_{rol}", *separa_finestra(nom[len(prefix) :])
    if nom.startswith("g3_"):
        return "g3", *separa_finestra(nom[3:])
    return "", nom, ""


def familia(nom: str) -> str:
    if nom in FAMILIA_GRUP1:
        return FAMILIA_GRUP1[nom]
    prefix, base, finestra = parts(nom)
    taula = FAMILIA_ESTADISTIC if prefix.startswith("g2") else FAMILIA_GRAF
    if prefix and base in taula and (finestra == "") == (base in SENSE_FINESTRA):
        return f"{prefix}_{taula[base]}"
    raise KeyError(f"Variable sense família: {nom}")


def finestra_de(nom: str) -> str:
    return parts(nom)[2]


def taula_families(noms) -> pl.DataFrame:
    files = [
        {
            "variable": n,
            "grup": FAMILIES[familia(n)][0],
            "familia": familia(n),
            "finestra": finestra_de(n),
            "descripcio": FAMILIES[familia(n)][1],
        }
        for n in noms
    ]
    esquema = {c: pl.String for c in ("variable", "grup", "familia", "finestra", "descripcio")}
    return pl.DataFrame(files, schema=esquema)


def per_familia(noms) -> dict[str, list[str]]:
    """Família i les seves variables, en l'ordre de FAMILIES; només les famílies no buides."""
    resultat: dict[str, list[str]] = {f: [] for f in FAMILIES}
    for n in noms:
        resultat[familia(n)].append(n)
    return {f: v for f, v in resultat.items() if v}


def comprova_particio(noms) -> dict[str, list[str]]:
    """Cada variable en una sola família i cap família buida (per a un conjunt complet)."""
    noms = list(noms)
    if len(set(noms)) != len(noms):
        raise AssertionError("Hi ha noms de variable repetits.")
    grups = per_familia(noms)
    pla = [n for v in grups.values() for n in v]
    if sorted(pla) != sorted(noms):
        raise AssertionError("La partició per famílies no cobreix exactament les variables.")
    buides = [f for f in FAMILIES if f not in grups]
    if buides:
        raise AssertionError(f"Famílies sense variables: {buides}")
    if set(GRUP1) != set(FAMILIA_GRUP1):
        raise AssertionError("FAMILIA_GRUP1 no coincideix amb les variables del grup 1.")
    return grups
