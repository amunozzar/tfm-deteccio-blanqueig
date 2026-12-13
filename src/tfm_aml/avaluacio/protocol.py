"""Bloc 3: protocol d'avaluació (configs/protocol.yaml).

El protocol es construeix en dues fases. La tasca «bloc3 decisions» (Bloc 3a) hi escriu les
decisions que surten de l'anàlisi exploratòria: el tram final, les hores d'arrencada, les
variables excloses i el pressupost d'alertes. Al Bloc 3b, «bloc3 esborrany-protocol» hi afegeix
els plecs, els llindars, les mètriques i el bootstrap; «bloc3 descriu-plecs» en fa la taula
descriptiva (sense cap model), i «bloc3 congela-protocol» hi afegeix la prevalença de referència
i les alertes de cada finestra, el congela i en desa la signatura. A partir de llavors no es pot
modificar: qualsevol canvi necessita una versió nova i una entrada al registre.
"""

import hashlib
import json
from datetime import datetime, timedelta
from typing import Any, Optional

import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.particio import FORMAT_TALL, talls_cronologics
from tfm_aml.configuracio import RUTA_CONFIGS, RUTA_INFORMES
from tfm_aml.dades.ingesta import RUTA_TRANSACCIONS
from tfm_aml.eda.comu import MINIM_TRANSACCIONS_HORA_NUCLI, RUTA_EDA

registre = missatges.obte(__name__)

RUTA_PROTOCOL = RUTA_CONFIGS / "protocol.yaml"
ETIQUETA = "protocol-v1"
# Decisions de criteri que no surten d'un càlcul (vegeu les evidències que s'hi desen).
HORES_ARRENCADA = 24
VARIABLES_EXCLOSES = ["dia_setmana"]
ALERTES_DIA = 240
GRAELLA_PRESSUPOSTOS = [240, 500, 1000, 2000]
POLITIQUES_TRAM = {"A": "mantenir_tot", "B": "retallar", "C": "informar_de_tots_dos"}


def carrega_protocol() -> dict[str, Any]:
    """Contingut de configs/protocol.yaml (diccionari buit si encara no existeix)."""
    if not RUTA_PROTOCOL.exists():
        return {}
    return yaml.safe_load(RUTA_PROTOCOL.read_text(encoding="utf-8")) or {}


def escriu_protocol(protocol: dict[str, Any]) -> None:
    text = yaml.safe_dump(protocol, sort_keys=False, allow_unicode=True, width=100)
    RUTA_PROTOCOL.write_text(text, encoding="utf-8", newline="\n")


def assegura_no_congelat(accio: str) -> None:
    """Atura l'execució si el protocol ja està congelat."""
    if carrega_protocol().get("congelat"):
        raise SystemExit(
            f"El protocol {ETIQUETA} està congelat: no es pot {accio}. Cal una versió nova i una "
            "entrada al registre."
        )


def hora(text: str) -> datetime:
    return datetime.strptime(text, FORMAT_TALL)


def evidencia_arrencada() -> str:
    """Files i positius del format Reinvestment, que només apareix el primer dia."""
    formats = pl.read_csv(RUTA_EDA / "etiquetes" / "prevalenca_per_payment_format.csv")
    fila = formats.filter(pl.col("payment_format") == "Reinvestment").row(0, named=True)
    per_dia = pl.read_csv(RUTA_EDA / "seguiment" / "format_per_dia.csv")
    dies = int((per_dia["Reinvestment"] > 0).sum())
    return (
        f"Reinvestment ({fila['n']} files, {fila['n_positius']} positius) només existeix "
        f"{'el primer dia' if dies == 1 else f'en {dies} dies'}; "
        "arrencada en fred de les finestres."
    )


def psi_dia_setmana() -> float:
    deriva = pl.read_csv(RUTA_EDA / "deriva" / "deriva_arrencada0h.csv")
    fila = deriva.filter(
        (pl.col("poblacio") == "totes")
        & (pl.col("variable") == "dia_setmana")
        & (pl.col("metrica") == "psi")
    )
    return float(fila["entrenament->validacio"][0])


def seccions_eda() -> dict[str, Any]:
    """Seccions del protocol que surten de l'anàlisi exploratòria (Bloc 2)."""
    resum = json.loads((RUTA_EDA / "temporal" / "resum.json").read_text(encoding="utf-8"))
    tall = datetime.strptime(resum["tall_final"], "%Y-%m-%d %H:%M:%S")
    marques = pl.read_parquet(RUTA_TRANSACCIONS, columns=["timestamp"])["timestamp"]
    final_entrenament, final_validacio = talls_cronologics(marques)
    return {
        "particio_cronologica": {
            "fraccio_entrenament": 0.6,
            "fraccio_validacio": 0.2,
            "final_entrenament": final_entrenament.strftime(FORMAT_TALL),
            "final_validacio": final_validacio.strftime(FORMAT_TALL),
        },
        "tram_final": {
            "politica": POLITIQUES_TRAM[resum["politica_recomanada"]],
            "tall": tall.strftime(FORMAT_TALL),
            "minim_transaccions_hora_nucli": MINIM_TRANSACCIONS_HORA_NUCLI,
            "regla": resum["regla_decisio"],
        },
        "arrencada": {
            "hores": HORES_ARRENCADA,
            "regla": (
                "Les primeres hores alimenten l'estat de les variables, però no entren a "
                "l'entrenament ni a l'avaluació."
            ),
            "evidencia": evidencia_arrencada(),
        },
        "variables": {
            "excloses": VARIABLES_EXCLOSES,
            "nota": (
                f"PSI del dia de la setmana {psi_dia_setmana():.1f} entre l'entrenament i la "
                "validació: la composició de dies de cada partició és estructural."
            ),
        },
        "pressupost": {
            "alertes_dia": ALERTES_DIA,
            "graella": GRAELLA_PRESSUPOSTOS,
            "vista_avaluacio": "prova_nucli",
        },
    }


def tall_final_protocol() -> datetime:
    return hora(carrega_protocol()["tram_final"]["tall"])


def hores_arrencada() -> int:
    return int(carrega_protocol()["arrencada"]["hores"])


def decisions(arguments: list[str]) -> int:
    """Tasca «bloc3 decisions»: escriu a l'esborrany del protocol les decisions de l'EDA."""
    assegura_no_congelat("tornar a escriure les decisions de l'EDA")
    protocol = carrega_protocol()
    protocol.update({"versio": 1, "etiqueta": ETIQUETA, "congelat": False})
    protocol.update(seccions_eda())
    escriu_protocol(protocol)
    tram = protocol["tram_final"]
    registre.info(f"Tram final: política {tram['politica']}, des de {tram['tall']}")
    registre.info(f"Arrencada: {HORES_ARRENCADA} h. {protocol['arrencada']['evidencia']}")
    registre.info(f"Variables excloses: {', '.join(VARIABLES_EXCLOSES)}")
    registre.info(f"Escrit: {RUTA_PROTOCOL} (esborrany, sense congelar)")
    return 0


# Bloc 3b: esborrany complet, descripció dels plecs, congelació i verificació

RUTA_SIGNATURA = RUTA_CONFIGS / "protocol.sha256"
RUTA_INFORMES_PROTOCOL = RUTA_INFORMES / "protocol"
ORIGEN = "2022-09-01 00:00"
PLECS = 3
HORES_VALIDACIO = 40
HORES_PROVA = 40
MINIM_POSITIUS = {"entrenament": 500, "validacio": 300, "prova": 300}
REPLIQUES_BOOTSTRAP = 1000


def seccio_plecs(protocol: dict) -> dict:
    from tfm_aml.avaluacio.plecs import talls_esborrany

    origen = hora(ORIGEN)
    inici = origen + timedelta(hours=int(protocol["arrencada"]["hores"]))
    return {
        "esquema": "origen_mobil_expansiu",
        "origen": ORIGEN,
        "inici_entrenament": inici.strftime(FORMAT_TALL),
        "k": PLECS,
        "hores_validacio": HORES_VALIDACIO,
        "hores_prova": HORES_PROVA,
        "purga": "cap",
        "evidencia_purga": (
            "Bloc 3a: S1p contra S1sub; la pèrdua de S1p es deu al nombre de positius, no als "
            "intents tallats."
        ),
        "minim_positius": MINIM_POSITIUS,
        "talls": talls_esborrany(
            hora(protocol["tram_final"]["tall"]), PLECS, HORES_VALIDACIO, HORES_PROVA
        ),
    }


def seccio_llindars() -> dict:
    return {
        "ajust": "validacio",
        "aplicacio": "prova",
        "reentrena_despres": False,
        "regla": "puntuació >= llindar",
        "raons_cost": [10, 50, 100, 500],
        "unitat_cost": (
            "Cost d'un fals positiu 1 i d'un fals negatiu igual a la raó. El llindar minimitza "
            "raó · FN + FP a la validació; si el mínim és no alertar, el llindar és infinit."
        ),
        "punt_pressupost": {
            "alertes_dia": ALERTES_DIA,
            "regla": (
                "k = ceil(240 · dies de la finestra); capacitat fixa, independent del nombre de "
                "files; sense llindar"
            ),
        },
        "llindar_pressupost": (
            "Llindar de validació que dona 240 alertes al dia a la validació, aplicat sense canvis "
            "a la prova (diagnòstic de deriva)"
        ),
    }


def seccio_metriques() -> dict:
    return {
        "principal": "ap_std",
        "ap": (
            "Precisió mitjana amb empats (scikit-learn), estandarditzada a pi_ref "
            "(Siblini et al., 2020)"
        ),
        "lift": ["ap / prevalença", "precisió a k / prevalença"],
        "punt_operatiu": {
            "alertes_dia": ALERTES_DIA,
            "informa": ["precisio", "recall", "recall_normalitzat"],
        },
        "pressupostos_sensibilitat": [500, 1000, 2000],
        "cost_esperat": {
            "raons": [10, 50, 100, 500],
            "informa": ["cost_relatiu", "alertes_dia", "precisio", "recall"],
        },
        "recall_per_tipologia": {
            "pressupostos": [240, 1000],
            "amb_i_sense_intent": True,
            "nota": "La tipologia només serveix per avaluar, mai com a variable.",
        },
        "tram_final": "AP de l'últim plec amb el tram final i sense",
        "agregacio": (
            "Macro entre plecs; micro (ponderada pels positius) per al recall per tipus i tipologia"
        ),
        "addicionals": ["ap_std_a_pi_ref", "ap_nomes_ach"],
    }


def seccio_bootstrap() -> dict:
    return {
        "unitat_positius": "id_intent (cada positiu sense intent és un clúster)",
        "unitat_negatius": "bloc d'una hora",
        "hores_bloc_negatius": 1,
        "repliques": REPLIQUES_BOOTSTRAP,
        "nivell": 0.95,
        "metode": "percentil",
        "llavor": 2024,
        "aparellat": True,
        "estratificat": True,
        "per_que_no_dies": "5 dies de prova en total: 5 blocs de dia no permeten remostrejar",
        "condicional": (
            "Models entrenats i llindars fixats: l'interval recull el soroll de la mostra de "
            "prova, no el de l'entrenament"
        ),
        "regla_placebo": (
            "Una diferència entre models és real si l'interval aparellat no conté 0 i supera la "
            "diferència màxima entre llavors del model de referència (Bouthillier et al., 2021)"
        ),
    }


def seccions_bloc3b(protocol: dict) -> dict:
    return {
        "plecs": seccio_plecs(protocol),
        "llindars": seccio_llindars(),
        "metriques": seccio_metriques(),
        "bootstrap": seccio_bootstrap(),
        "eficiencia": {
            "computacional": [
                "segons_entrenament",
                "segons_puntuacio",
                "files_per_segon",
                "bytes_model",
                "kg_co2",
            ],
            "operativa": ["recall_normalitzat240"],
            "latencia_flux": "Es mesura a la plataforma (Bloc 10), no aquí",
        },
        "model_referencia": {
            "nom": "xgb_mini",
            "llavor_referencia": 0,
            "parametres": "tfm_aml.avaluacio.ablacio.PARAMETRES",
            "arbres": "parada anticipada a la validació de cada plec (aucpr, 50 rondes, màxim 800)",
            "minims": ["ach", "random"],
            "llavors": 3,
        },
    }


def esborrany_protocol(arguments: list[str]) -> int:
    """Tasca «bloc3 esborrany-protocol»: afegeix els plecs, les mètriques i el bootstrap."""
    from tfm_aml.avaluacio.plecs import comprova

    assegura_no_congelat("reescriure l'esborrany")
    protocol = carrega_protocol()
    if "arrencada" not in protocol:
        raise SystemExit("Falten les decisions de l'EDA: executa primer «bloc3 decisions».")
    protocol.update(seccions_bloc3b(protocol))
    protocol["pressupost"]["regla"] = (
        "capacitat fixa per unitat de temps: k = ceil(alertes al dia · dies de la finestra); no "
        "depèn del nombre de files (D6)"
    )
    protocol["congelat"] = False
    escriu_protocol(protocol)
    for tall in protocol["plecs"]["talls"]:
        registre.info(
            f"{tall['nom']}: entrenament des de {protocol['plecs']['inici_entrenament']} "
            f"fins a {tall['final_entrenament']}, validació fins a {tall['final_validacio']}, "
            f"prova fins a {tall['final_prova']}"
        )
    problemes = comprova(protocol)
    registre.info("Problemes: " + ("; ".join(problemes) if problemes else "cap"))
    return 1 if problemes else 0


def signatura(protocol: dict) -> str:
    """SHA-256 del contingut, independent de l'ordre de les claus i del format del fitxer."""
    text = json.dumps(protocol, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def verifica(protocol: Optional[dict] = None) -> tuple[bool, str]:
    protocol = carrega_protocol() if protocol is None else protocol
    if not protocol.get("congelat"):
        return False, "el protocol no està congelat"
    if not RUTA_SIGNATURA.exists():
        return False, f"falta {RUTA_SIGNATURA.name}"
    esperada = RUTA_SIGNATURA.read_text(encoding="ascii").strip()
    actual = signatura(protocol)
    if actual != esperada:
        return False, f"signatura diferent: {actual[:12]} i {esperada[:12]}"
    return True, f"signatura correcta ({actual[:12]})"


def protocol_congelat() -> dict:
    """Protocol congelat i verificat; atura l'execució si no ho és."""
    protocol = carrega_protocol()
    correcte, missatge = verifica(protocol)
    if not correcte:
        raise SystemExit(f"El protocol no es pot fer servir per avaluar models: {missatge}.")
    return protocol


def verifica_protocol(arguments: list[str]) -> int:
    """Tasca «bloc3 verifica-protocol»."""
    correcte, missatge = verifica()
    registre.info(f"[{'OK' if correcte else 'ERROR'}] Protocol {ETIQUETA}: {missatge}")
    return 0 if correcte else 1
