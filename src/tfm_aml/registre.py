"""Registre de desviacions i preregistres (configs/registre.yaml).

Cada entrada es tanca una sola vegada: la tasca «bloc0 registra» hi afegeix la data de registre i
una empremta SHA-256 del seu contingut. A partir d'aquell moment, qualsevol canvi a l'entrada fa
que la verificació falli. Els blocs que depenen d'un preregistre criden assegura_registrada()
abans de calcular res.
"""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

import yaml

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_CONFIGS

registre = missatges.obte(__name__)

RUTA_REGISTRE = RUTA_CONFIGS / "registre.yaml"
CAMPS_OBLIGATORIS = (
    "id",
    "titol",
    "data_original",
    "commit_original",
    "canvi",
    "motiu",
    "impacte",
    "regles",
    "prediccions",
)


def llegeix(ruta: Path = RUTA_REGISTRE) -> list[dict[str, Any]]:
    """Retorna la llista d'entrades del registre."""
    with open(ruta, encoding="utf-8") as fitxer:
        return (yaml.safe_load(fitxer) or {}).get("entrades", [])


def calcula_empremta(entrada: dict[str, Any]) -> str:
    """SHA-256 del contingut de l'entrada, sense el camp empremta, en JSON canònic."""
    contingut = {clau: valor for clau, valor in entrada.items() if clau != "empremta"}
    text = json.dumps(contingut, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def classifica(entrades: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Separa els identificadors en tancades, alterades, pendents i incompletes."""
    grups: dict[str, list[str]] = {
        "tancades": [],
        "alterades": [],
        "pendents": [],
        "incompletes": [],
    }
    for entrada in entrades:
        identificador = str(entrada.get("id"))
        if "empremta" in entrada:
            correcta = entrada["empremta"] == calcula_empremta(entrada)
            grups["tancades" if correcta else "alterades"].append(identificador)
        elif all(camp in entrada for camp in CAMPS_OBLIGATORIS):
            grups["pendents"].append(identificador)
        else:
            grups["incompletes"].append(identificador)
    return grups


def identificadors_repetits(entrades: list[dict[str, Any]]) -> list[str]:
    vistos, repetits = set(), []
    for entrada in entrades:
        identificador = str(entrada.get("id"))
        if identificador in vistos:
            repetits.append(identificador)
        vistos.add(identificador)
    return repetits


def escriu(entrades: list[dict[str, Any]], ruta: Path = RUTA_REGISTRE) -> None:
    """Desa el registre i conserva els comentaris de capçalera del fitxer."""
    capcalera = []
    if ruta.exists():
        for linia in ruta.read_text(encoding="utf-8").splitlines():
            if not linia.startswith("#"):
                break
            capcalera.append(linia)
    cos = yaml.safe_dump({"entrades": entrades}, allow_unicode=True, sort_keys=False, width=100)
    text = "\n".join(capcalera + [cos.rstrip("\n")]) + "\n"
    ruta.write_text(text, encoding="utf-8", newline="\n")


def tanca(entrades: list[dict[str, Any]], avui: Optional[str] = None) -> list[str]:
    """Tanca les entrades pendents (data i empremta) i retorna els seus identificadors."""
    avui = avui or date.today().isoformat()
    tancades = []
    for entrada in entrades:
        if "empremta" in entrada or not all(camp in entrada for camp in CAMPS_OBLIGATORIS):
            continue
        entrada["data_registre"] = avui
        entrada["empremta"] = calcula_empremta(entrada)
        tancades.append(str(entrada["id"]))
    return tancades


def assegura_registrada(identificador: str, ruta: Path = RUTA_REGISTRE) -> dict[str, Any]:
    """Atura l'execució si l'entrada no existeix, no està tancada o ha canviat."""
    for entrada in llegeix(ruta):
        if str(entrada.get("id")) != identificador:
            continue
        if "empremta" not in entrada:
            raise SystemExit(f"{identificador} encara no està tancada: executa «bloc0 registra».")
        if entrada["empremta"] != calcula_empremta(entrada):
            raise SystemExit(f"{identificador} ha canviat després de tancar-la.")
        return entrada
    raise SystemExit(f"{identificador} no és al registre.")


def verifica_registre(arguments: list[str]) -> int:
    """Tasca «bloc0 verifica»: una línia per entrada; retorna 1 si n'hi ha d'alterades."""
    entrades = llegeix()
    grups = classifica(entrades)
    per_id = {str(entrada.get("id")): entrada for entrada in entrades}
    for identificador in grups["tancades"]:
        entrada = per_id[identificador]
        registre.info(
            f"[OK] {identificador}: tancada el {entrada['data_registre']}, "
            f"empremta {entrada['empremta'][:12]}"
        )
    for identificador in grups["pendents"]:
        registre.info(f"[PENDENT] {identificador}: encara no està tancada")
    for identificador in grups["incompletes"]:
        registre.info(f"[ERROR] {identificador}: hi falten camps obligatoris")
    for identificador in grups["alterades"]:
        registre.info(f"[ERROR] {identificador}: ha canviat després de tancar-la")
    for identificador in identificadors_repetits(entrades):
        registre.info(f"[ERROR] {identificador}: l'identificador està repetit")
    errors = grups["alterades"] + grups["incompletes"] + identificadors_repetits(entrades)
    return 1 if errors else 0


def registra_pendents(arguments: list[str]) -> int:
    """Tasca «bloc0 registra»: tanca les entrades pendents si cap entrada tancada ha canviat."""
    entrades = llegeix()
    grups = classifica(entrades)
    if grups["alterades"] or grups["incompletes"] or identificadors_repetits(entrades):
        registre.info(
            "[ERROR] El registre té errors; no s'ha tancat res. Executa «bloc0 verifica»."
        )
        return 1
    tancades = tanca(entrades)
    if not tancades:
        registre.info("No hi ha cap entrada pendent.")
        return 0
    escriu(entrades)
    for entrada in entrades:
        if str(entrada["id"]) in tancades:
            registre.info(f"Tancada {entrada['id']}: empremta {entrada['empremta'][:12]}")
    return 0
