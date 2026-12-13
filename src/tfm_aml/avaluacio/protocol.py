"""Bloc 3: protocol d'avaluació (configs/protocol.yaml).

El protocol es construeix en dues fases. La tasca «bloc3 decisions» (Bloc 3a) hi escriu les
decisions que surten de l'anàlisi exploratòria: el tram final, les hores d'arrencada, les
variables excloses i el pressupost d'alertes. El Bloc 3b hi afegirà els plecs, les mètriques i el
bootstrap i el congelarà amb una signatura; a partir de llavors no es pot modificar.
"""

import json
from datetime import datetime
from typing import Any

import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.particio import FORMAT_TALL, talls_cronologics
from tfm_aml.configuracio import RUTA_CONFIGS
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
