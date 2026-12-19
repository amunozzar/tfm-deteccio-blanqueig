"""Bloc 10b (D27): explicació de les alertes en directe i descripcions llegibles.

Per a cada alerta de comb_s6_e6, els elements i les importàncies són els de D25, a l'escala de la
combinació: les variables d'e4_s6 amb TreeSHAP dividit pel doble de la desviació de validació
d'e4_s6, i les transaccions de context de l'arbre de l'E6 amb l'oclusió dividida pel doble de la
desviació de l'E6. A diferència de D25, el grup 1 de l'E6 no s'oclou en directe (només hi entra
per la part d'e4_s6). El format de pagament es mostra a part, com a condició, perquè encapçala
gairebé totes les explicacions (D25) i no distingeix una alerta d'una altra.

Per a les alertes d'e4_s6, les raons són les cinc variables amb més TreeSHAP en valor absolut
(com a D15).
"""

import numpy as np

from tfm_aml.variables.families import FAMILIES, familia, parts
from tfm_aml.variables.minimes import ORDRE_FORMATS, ORDRE_MONEDES

PRINCIPALS = 5
PREFIX_ARESTA = "aresta:"

GRUP1 = {
    "g1_log_import": "import (log10 USD)",
    "g1_format": "format de pagament",
    "g1_moneda_pagada": "moneda pagada",
    "g1_moneda_diferent": "canvi de moneda",
    "g1_mateix_banc": "mateix banc",
    "g1_autobucle": "el compte es paga a si mateix",
    "g1_hora_sin": "hora del dia (sinus)",
    "g1_hora_cos": "hora del dia (cosinus)",
    "g1_import_rodo": "import rodó",
    "g1_log_diferencia_import": "diferència entre l'import pagat i el rebut (log)",
}
GRUP2 = {
    "sortides": "pagaments sortints",
    "entrades": "cobraments entrants",
    "import_sortides": "import sortint (log)",
    "import_entrades": "import entrant (log)",
    "contraparts_noves": "contraparts noves",
    "recencia": "temps des de l'activitat anterior (log s)",
}
GRUP3 = {
    "parella_n": "transferències anteriors d'aquest origen a aquest destí",
    "parella_recencia": "temps des de l'última transferència de la parella (log s)",
    "inversa_n": "transferències anteriors en sentit invers",
    "inversa_recencia": "temps des de l'última transferència en sentit invers (log s)",
    "cicles2": "cicles de 2 comptes",
    "cicles3": "cicles de 3 comptes",
    "abanic_sortida2": "comptes a dos salts des de l'origen",
    "abanic_entrada2": "comptes a dos salts cap al destí",
}


def text_valor(nom: str, valor: float) -> str:
    if valor is None or np.isnan(float(valor)):
        # Una recència sense valor vol dir que no hi ha cap transferència anterior a la finestra.
        return "cap d'anterior" if nom.endswith("recencia") else "sense dada"
    if nom == "g1_format":
        k = int(round(valor))
        return ORDRE_FORMATS[k] if 0 <= k < len(ORDRE_FORMATS) else "desconegut"
    if nom == "g1_moneda_pagada":
        k = int(round(valor))
        return ORDRE_MONEDES[k] if 0 <= k < len(ORDRE_MONEDES) else "desconeguda"
    if nom in ("g1_moneda_diferent", "g1_mateix_banc", "g1_autobucle", "g1_import_rodo"):
        return "sí" if valor >= 0.5 else "no"
    return f"{float(valor):.3g}".replace(".", ",")


def text_import(valor: float) -> str:
    """Import amb separador de milers i coma decimal, com a la resta del quadre."""
    return f"{float(valor):,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def descriu(nom: str, valor: float) -> str:
    """Descripció llegible d'una variable amb el seu valor."""
    if nom in GRUP1:
        return f"{GRUP1[nom]}: {text_valor(nom, valor)}"
    prefix, base, finestra = parts(nom)
    if prefix.startswith("g2"):
        rol = "de l'origen" if prefix.endswith("origen") else "del destí"
        etiqueta = f"{GRUP2.get(base, base)} {rol}"
    else:
        etiqueta = GRUP3.get(base, base)
    if finestra:
        etiqueta += f" ({finestra})"
    return f"{etiqueta}: {text_valor(nom, valor)}"


def grup_de(nom: str) -> str:
    """Grup de la memòria (Grup 1, 2 o 3) d'una variable; Context per a una aresta."""
    if nom.startswith(PREFIX_ARESTA):
        return "Context"
    try:
        return FAMILIES[familia(nom)][0]
    except KeyError:
        return ""


def mapa_atributs(atributs: dict) -> dict:
    """Columnes de cada variable del grup 1 als atributs de l'E6 (ordre de e5.atributs_arestes)."""
    from tfm_aml.models.logistica import BINARIES, CATEGORIQUES, NUMERIQUES

    mapa, posicio = {}, 0
    for nom in (*NUMERIQUES, *BINARIES):
        mapa[nom] = {"columnes": [posicio], "valors": None}
        posicio += 1
    for nom in CATEGORIQUES:
        valors = np.array(atributs["categoriques"][nom])
        mapa[nom] = {"columnes": list(range(posicio, posicio + len(valors))), "valors": valors}
        posicio += len(valors)
    return mapa


def contribucions_e4(servei, x_e4: np.ndarray) -> np.ndarray:
    """TreeSHAP a l'escala del logit (una fila per alerta, una columna per variable)."""
    from tfm_aml.models.explicabilitat import contribucions

    return contribucions(servei.e4, x_e4, servei.arbres)[0]


def oclusio_e6(servei, fila_graf: int) -> tuple[np.ndarray, np.ndarray]:
    """(identificadors de les transaccions de context, caiguda del logit en treure cadascuna)."""
    from tfm_aml.models.explicacions import Gnn

    estat = servei.gnn
    mapa = mapa_atributs(estat.atributs)
    ev = Gnn("e6", estat.xarxa, estat.entorn, mapa, {}, 0.0, 1.0)
    e = ev.prepara(int(fila_graf))
    arestes = e["arestes"]
    if not len(arestes):
        return np.zeros(0, np.int64), np.zeros(0)
    conjunts = [set()] + [{f"{PREFIX_ARESTA}{a}"} for a in arestes]
    lg = ev.logits(e, conjunts, [False] * len(conjunts))
    return estat.ids_graf[arestes], lg[0] - lg[1:]


def raons_comb(noms, valors, phi, ids_context, delta, desc_context, escala) -> list[dict]:
    """Condició de format i els cinc elements següents de l'alerta, a l'escala de la combinació."""
    elements = [
        {
            "tipus": "variable",
            "element": n,
            "descripcio": descriu(n, v),
            "valor": float(v),
            "contribucio": float(c / (2 * escala["e4_s6"])),
        }
        for n, v, c in zip(noms, valors, phi, strict=True)
    ]
    elements += [
        {
            "tipus": "aresta",
            "element": f"{PREFIX_ARESTA}{int(i)}",
            "descripcio": desc_context(int(i)),
            "valor": float("nan"),
            "contribucio": float(d / (2 * escala["e6"])),
        }
        for i, d in zip(ids_context, delta, strict=True)
    ]
    format_ = next(e for e in elements if e["element"] == "g1_format")
    format_["tipus"] = "condicio"
    resta = sorted(
        (e for e in elements if e["element"] != "g1_format"), key=lambda e: -e["contribucio"]
    )
    return [format_, *resta[:PRINCIPALS]]


def raons_e4(noms, valors, phi) -> list[dict]:
    ordre = np.argsort(-np.abs(phi), kind="stable")[:PRINCIPALS]
    return [
        {
            "tipus": "variable",
            "element": noms[j],
            "descripcio": descriu(noms[j], valors[j]),
            "valor": float(valors[j]),
            "contribucio": float(phi[j]),
        }
        for j in ordre
    ]


def coherent(raons: list[dict]) -> bool:
    """Criteri de D15: alguna de les tres primeres raons (sense la condició de format) és una
    variable del grup 2 o del grup 3 o, a la combinació, una transacció de context."""
    tres = [r for r in raons if r["tipus"] != "condicio"][:3]
    return any(
        r["tipus"] == "aresta" or grup_de(r["element"]) in ("Grup 2", "Grup 3") for r in tres
    )
