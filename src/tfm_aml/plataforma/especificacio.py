"""Bloc 10: especificacions de la plataforma (D15, tornada a registrar, i D26).

D15 és el sistema complet del repositori antic (Bloc 11b antic): lots d'un minut, e4_s6 del plec F3
calibrat, regles E0 en el mateix flux, base de dades, latència, cost, capacitat i injecció de
patrons. El seu codi arriba al Bloc 10b.

D26 (Bloc 10a) afegeix a la plataforma l'E6 en flux i la combinació comb_s6_e6 (D23), que és el
model que se serveix, amb e4_s6 i l'E6 com a comparació.
"""

from tfm_aml.configuracio import RUTA_DADES_PROCESSADES, RUTA_INFORMES

RUTA_PAQUET = RUTA_DADES_PROCESSADES / "plataforma"
RUTA_INFORMES_PLATAFORMA = RUTA_INFORMES / "plataforma"
PLEC, LLAVOR = "F3", 0
SERVIT = "comb_s6_e6"
MODELS = ("e4_s6", "e6", "comb_s6_e6")

ESPECIFICACIO_D15 = {
    "versio": 1,
    "d14_signatura": "7151b834963bd3f8efcd8aac3ca619a463cdb3430191ff76503fed5d9cd70a92",
    "delta_operacio_s": 60,
    "delta_d9_s": 900,
    "model": {
        "nom": "e4_s6",
        "plec": PLEC,
        "llavor": LLAVOR,
        "decisio": "puntuació crua >= llindar k240 de la validació",
    },
    "regles": {
        "motor": "E0 (D10, configs/regles.yaml)",
        "decisio": "almenys una regla activada (motor binari)",
    },
    "capacitat_alertes_dia": 240,
    "raons_cost": [10, 100],
    "criteri_latencia_s": 120,
    "injeccio": {
        "tipologies": ["FAN-OUT", "FAN-IN", "CYCLE", "SCATTER-GATHER"],
        "formats": ["ACH", "Wire"],
        "repeticions": 5,
        "llavor": 2026,
        "import_usd": [10000.0, 20000.0],
        "moneda": "US Dollar",
        "comptes": "nous i aïllats de la resta (cap transacció amb comptes existents)",
        "detectat": "almenys una transacció del patró arriba al llindar k240",
        "coherent": "alguna de les tres primeres raons TreeSHAP de l'alerta més alta del patró és "
        "una variable del grup 2 o del grup 3",
    },
}

REFERENCIA_BLOC11 = {
    60: {
        "alertes": 440,
        "precisio": 0.825,
        "recall": 0.44106925880923453,
        "ap_std": 0.5446665463811965,
    },
    900: {
        "alertes": 503,
        "precisio": 0.731610337972167,
        "recall": 0.4471445929526124,
        "ap_std": 0.5173015955923149,
    },
}

ESPECIFICACIO_D26 = {
    "versio": 1,
    "plec": PLEC,
    "llavor": LLAVOR,
    "servit": SERVIT,
    "models": list(MODELS),
    "delta_s": 60,
    "deltes_e4_s6": [60, 900],
    "finestra_gnn_minuts": 1440,
    "decisio": "puntuació crua (z a la combinació) >= llindar k240 de la validació del model",
    "calibratge": {
        "e4_s6": "calibrador isotònic de D14",
        "comb_s6_e6": "isotònic ajustat a la validació del plec (mètode de D14)",
        "e6": "cap (només comparació)",
    },
    "paritat": {
        "rtol": 1e-5,
        "atol": 1e-6,
        "e4_s6_i_e6": "probabilitats del flux contra les desades a totes les files de prova",
        "comb_s6_e6": "mateixa decisió d'alerta a totes les files de prova",
    },
    "criteri_latencia_s": 120,
    "referencia_bloc11": {str(k): v for k, v in REFERENCIA_BLOC11.items()},
}


ESPECIFICACIO_D27 = {
    "versio": 1,
    "plec": PLEC,
    "llavor": LLAVOR,
    "servit": SERVIT,
    "delta_s": 60,
    "sistemes": [SERVIT, "e4_s6", "e6", "regles E0 (D10, motor binari: almenys una regla)"],
    "injeccio": "la de D15: mateixos patrons, mateixa llavor i mateixa seqüència aleatòria",
    "deteccio": "almenys una transacció del patró arriba al llindar k240 del model",
    "coherencia": {
        "e4_s6": "criteri de D15 (tres primeres raons TreeSHAP per valor absolut)",
        SERVIT: "alguna de les tres primeres raons, sense la condició de format, és una variable "
        "del grup 2 o del grup 3 o una transacció de context de l'E6",
    },
    "explicacio": "D25 a l'escala de la combinació, sense oclusió del grup 1 de l'E6; format com a "
    "condició a part; cinc elements",
    "paritat": "regla AG de D26 per a les transaccions originals, amb els patrons injectats; "
    "puntuació de les regles E0 idèntica a la desada",
    "criteri_latencia_s": 120,
    "capacitat_alertes_dia": 240,
    "raons_cost": [10, 100],
    "directe": {"velocitat": 60, "port": 8050, "refresc_s": 1},
}


def signatura_d15() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D15)


def signatura_d26() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D26)


def signatura_d27() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D27)
