"""Punt d'entrada de les tasques: «python -m tfm_aml <bloc> <tasca> [arguments]».

Sense arguments, llista les tasques disponibles. Cada tasca és una funció que rep la llista
d'arguments restants i retorna 0 si tot ha anat bé i un altre valor si no.
"""

import importlib
import sys
from typing import Optional

from tfm_aml import missatges

# bloc -> tasca -> (mòdul, funció, descripció)
TASQUES: dict[str, dict[str, tuple[str, str, str]]] = {
    "bloc0": {
        "entorn": (
            "tfm_aml.entorn",
            "comprova_entorn",
            "Comprova Python, biblioteques, dades, projecte antic, disc i GPU",
        ),
        "gpu": (
            "tfm_aml.entorn",
            "compara_cpu_gpu",
            "Compara el temps d'entrenament d'XGBoost a la CPU i a la GPU",
        ),
        "bloqueja": (
            "tfm_aml.entorn",
            "bloqueja_versions",
            "Escriu requirements-lock.txt amb les versions instal·lades",
        ),
        "registra": (
            "tfm_aml.registre",
            "registra_pendents",
            "Tanca les entrades pendents del registre (data i empremta)",
        ),
        "verifica": (
            "tfm_aml.registre",
            "verifica_registre",
            "Comprova que cap entrada tancada del registre ha canviat",
        ),
    },
    "bloc1": {
        "ingesta": (
            "tfm_aml.dades.ingesta",
            "ingesta",
            "Verifica les dades d'IBM i construeix la taula de transaccions",
        ),
        "tipus-canvi": (
            "tfm_aml.dades.tipus_canvi",
            "tipus_canvi",
            "Estima els tipus de canvi a dòlars amb la partició d'entrenament",
        ),
        "tipologies": (
            "tfm_aml.dades.tipologies",
            "tipologies",
            "Assigna intent i tipologia a les transaccions de blanqueig",
        ),
        "tot": (
            "tfm_aml.dades.tasques",
            "tot",
            "Executa ingesta, tipus-canvi i tipologies, en aquest ordre",
        ),
        "paritat": (
            "tfm_aml.dades.paritat",
            "paritat",
            "Compara les sortides del Bloc 1 amb les del projecte antic",
        ),
    },
    "bloc2": {
        "qualitat": ("tfm_aml.eda.qualitat", "qualitat", "C1: qualitat de les dades"),
        "etiquetes": ("tfm_aml.eda.etiquetes", "etiquetes", "C2: prevalença i tipologies"),
        "temporal": (
            "tfm_aml.eda.temporal",
            "temporal",
            "C3: temps, tram final i sostre de recall",
        ),
        "deriva": ("tfm_aml.eda.deriva", "deriva_tasca", "C3b: deriva entre particions"),
        "xarxa": ("tfm_aml.eda.xarxa", "xarxa", "C4: graus i comptes implicats (entrenament)"),
        "artefactes": (
            "tfm_aml.eda.artefactes",
            "artefactes",
            "C5a: decimals, Benford i regularitat (entrenament)",
        ),
        "camuflatge": (
            "tfm_aml.eda.camuflatge",
            "camuflatge_tasca",
            "C5b: camuflatge, aïllament i cribratge de dreceres (entrenament)",
        ),
        "regles": ("tfm_aml.eda.regles", "regles", "C6: esborrany de la línia base de regles"),
        "seguiment": ("tfm_aml.eda.seguiment", "seguiment", "C7: diagnòstics de seguiment"),
        "figures": ("tfm_aml.eda.figures", "figures", "Dibuixa les sis figures de l'EDA"),
        "tot": (
            "tfm_aml.eda.tasques",
            "tot",
            "Executa les nou anàlisis amb una sola càrrega i dibuixa les figures",
        ),
        "paritat": (
            "tfm_aml.eda.paritat",
            "paritat",
            "Compara les xifres de l'EDA amb les del projecte antic",
        ),
    },
    "bloc3": {
        "decisions": (
            "tfm_aml.avaluacio.protocol",
            "decisions",
            "Escriu a l'esborrany del protocol les decisions de l'EDA",
        ),
        "variables-minimes": (
            "tfm_aml.variables.minimes",
            "variables_minimes",
            "Construeix les 16 variables mínimes (F-mini)",
        ),
        "ablacio": (
            "tfm_aml.avaluacio.ablacio",
            "ablacio",
            "Entrena l'ablació de particions i les quatre sensibilitats (GPU)",
        ),
        "informe-ablacio": (
            "tfm_aml.avaluacio.informe_ablacio",
            "informe_ablacio",
            "Resum, bootstrap per clústers i figura de l'ablació",
        ),
        "tot": (
            "tfm_aml.avaluacio.tasques",
            "tot",
            "Executa decisions, variables-minimes, ablacio i informe-ablacio",
        ),
        "esborrany-protocol": (
            "tfm_aml.avaluacio.protocol",
            "esborrany_protocol",
            "Afegeix al protocol els plecs, els llindars, les mètriques i el bootstrap",
        ),
        "descriu-plecs": (
            "tfm_aml.avaluacio.congelacio",
            "descriu_plecs",
            "Taula descriptiva dels plecs, sense cap model",
        ),
        "congela-protocol": (
            "tfm_aml.avaluacio.congelacio",
            "congela_protocol",
            "Calcula les referències, congela el protocol i en desa la signatura",
        ),
        "verifica-protocol": (
            "tfm_aml.avaluacio.protocol",
            "verifica_protocol",
            "Comprova que el protocol congelat no ha canviat",
        ),
        "executa-protocol": (
            "tfm_aml.avaluacio.execucio",
            "executa_protocol",
            "Puntua xgb_mini (GPU, 3 llavors), ach i random als tres plecs",
        ),
        "informe-protocol": (
            "tfm_aml.avaluacio.informe_protocol",
            "informe_protocol",
            "Mètriques, bootstrap per clústers, diferències aparellades i figura",
        ),
        "referencies": (
            "tfm_aml.avaluacio.tasques",
            "referencies",
            "Executa el protocol, l'informe i la sensibilitat amb blocs de 6 h",
        ),
        "paritat": (
            "tfm_aml.avaluacio.paritat",
            "paritat",
            "Compara el Bloc 3 amb el projecte antic (R1 i R2)",
        ),
        "diagnostic-cpu": (
            "tfm_aml.avaluacio.paritat",
            "diagnostic_cpu",
            "Torna a entrenar S1 a la CPU i en compara les puntuacions amb les antigues",
        ),
    },
    "bloc4": {
        "comprova-grups": (
            "tfm_aml.variables.comprovacions",
            "comprova_grups",
            "Truncament dels grups 2 i 3 i equivalència de l'historial de la parella",
        ),
        "finestres": (
            "tfm_aml.variables.finestres",
            "finestres",
            "Experiment de finestres del grup 2 (D7) i especificació de variables",
        ),
        "matriu": (
            "tfm_aml.variables.matriu",
            "matriu",
            "Construeix la matriu de variables dels grups 1, 2 i 3",
        ),
        "fuites": (
            "tfm_aml.variables.fuites",
            "fuites",
            "Proves de fuita i d'estabilitat de la matriu (models a la GPU)",
        ),
        "tot": (
            "tfm_aml.variables.tasques",
            "tot",
            "Executa comprova-grups, finestres, matriu i fuites",
        ),
        "paritat": (
            "tfm_aml.variables.paritat",
            "paritat",
            "Compara el Bloc 4a amb el projecte antic",
        ),
        "flux": (
            "tfm_aml.variables.flux",
            "flux",
            "Paritat entre la matriu per lots i el motor de servei per a cada delta",
        ),
        "delta": (
            "tfm_aml.variables.sensibilitat_delta",
            "delta",
            "Sensibilitat al delta dels microlots (D9) i delta d'operació",
        ),
        "paritat-microlots": (
            "tfm_aml.variables.paritat",
            "paritat_microlots",
            "Compara el Bloc 4b amb el projecte antic",
        ),
    },
    "bloc5": {
        "comprova-regles": (
            "tfm_aml.models.linies_base",
            "comprova_regles",
            "Reajusta les regles de l'E0 sense etiquetes i les compara amb les registrades (D10)",
        ),
        "executa": (
            "tfm_aml.models.linies_base",
            "executa",
            "Puntua l'E0 (--model e0) o l'E1 (--model e1) als tres plecs",
        ),
        "informe-5a": (
            "tfm_aml.models.tasques",
            "informe_5a",
            "Informe del protocol amb xgb_mini, e0 i e1",
        ),
        "paritat-5a": (
            "tfm_aml.models.paritat",
            "paritat_5a",
            "Compara el Bloc 5a amb el Bloc 8a antic",
        ),
        "diagnostic-e1": (
            "tfm_aml.models.paritat",
            "diagnostic_e1",
            "Diagnòstic de la diferència de l'E1 amb el projecte antic (regla R4)",
        ),
        "escala": (
            "tfm_aml.models.escala",
            "escala",
            "E2, E3 o E4 amb Optuna per plec (D11); --llavors 5 afegeix les llavors 1 a 4",
        ),
        "informe-5b": (
            "tfm_aml.models.tasques",
            "informe_5b",
            "Informe del protocol amb tota l'escala, de xgb_mini a l'E4",
        ),
        "paritat-5b": (
            "tfm_aml.models.paritat",
            "paritat_5b",
            "Regla R2 de D0 per a e2, e3 i e4",
        ),
        "diagnostic-escala": (
            "tfm_aml.models.paritat",
            "diagnostic_escala",
            "Estudi a la CPU contra l'antic o regla R3 amb els hiperparàmetres antics",
        ),
        "variant": (
            "tfm_aml.models.escala",
            "variant",
            "Una variant de D12, D13, D14, D19 o D20, amb cinc llavors",
        ),
        "informe-5c": (
            "tfm_aml.models.tasques",
            "informe_5c",
            "Informes del Bloc 5c (--conjunt 12, 23, 34, s1, s2, s3 o d)",
        ),
        "decisions-5c": (
            "tfm_aml.models.decisions",
            "decisions_5c",
            "Aplica les regles de decisió de D12 i D13",
        ),
        "paritat-5c": (
            "tfm_aml.models.paritat",
            "paritat_5c",
            "Regla R2 per a les variants i conclusions de D12 i D13 contra l'antic",
        ),
        "calibra": (
            "tfm_aml.models.calibratge",
            "calibra",
            "Calibratge isotònic de l'E4 i d'e4_s6, figura i regles A, B i C de D14",
        ),
        "paritat-calibratge": (
            "tfm_aml.models.calibratge",
            "paritat_calibratge",
            "Probabilitats calibrades del motor de servei contra les de fora de línia (D14)",
        ),
        "informe-5d": (
            "tfm_aml.models.tasques",
            "informe_5d",
            "Informe del protocol amb l'E4 i e4_s6 (cinc llavors)",
        ),
        "paritat-5d": (
            "tfm_aml.models.paritat",
            "paritat_5d",
            "Regla R2 d'e4_s6, calibratge contra l'antic i conclusions de D14",
        ),
        "explica": (
            "tfm_aml.models.explicabilitat",
            "explica_tasca",
            "Explicabilitat SHAP d'e4_s6 i de l'E4 (--antic: models antics a la CPU)",
        ),
        "figures": (
            "tfm_aml.memoria.figures_escala",
            "figures_tasca",
            "Figures de l'escala per a la memòria (--pr: corbes precisió-recall)",
        ),
        "paritat-5e": (
            "tfm_aml.models.paritat",
            "paritat_5e",
            "Explicabilitat: taules antigues amb el codi nou i conclusions del resultat nou",
        ),
    },
    "bloc6": {
        "gfp-entrada": (
            "tfm_aml.variables.gfp",
            "entrada",
            "Arestes i configuració per al Graph Feature Preprocessor (entorn auxiliar)",
        ),
        "gfp-comprova": (
            "tfm_aml.variables.gfp",
            "comprova",
            "Comprova les variables GFP de les ordenacions i les uneix",
        ),
        "diagnostic-ordre": (
            "tfm_aml.variables.ordre_minut",
            "diagnostic",
            "Diagnòstic de l'ordre de les transaccions dins del minut (D20)",
        ),
        "variant": (
            "tfm_aml.models.escala",
            "variant",
            "E4b i variants de D19 (gfp, gfp_sp, gfp_inv) i D20 (gfp_alea), amb cinc llavors",
        ),
        "decisions": (
            "tfm_aml.models.e4b",
            "decisions",
            "Regles A, B i C de D19 i regles E i F de D20",
        ),
        "informe": (
            "tfm_aml.models.e4b",
            "informe",
            "Informe del protocol amb e4_s6, l'E4b i les variants",
        ),
    },
    "bloc7": {
        "entorn": ("tfm_aml.models.e5", "entorn", "Versió de torch, GPU i memòria"),
        "graf": ("tfm_aml.models.e5", "graf", "Graf temporal de les GNN i resum dels veïnatges"),
        "comprova-graf": (
            "tfm_aml.models.e5",
            "comprova_graf",
            "Proves de fuita del graf temporal amb les dades reals",
        ),
        "pilot": (
            "tfm_aml.models.e5",
            "pilot",
            "Durada d'un pas d'entrenament i projecció del cost de la graella",
        ),
        "e5": ("tfm_aml.models.e5", "e5", "E5 (GraphSAGE) amb la graella de D21 i cinc llavors"),
        "decisions": ("tfm_aml.models.decisions_gnn", "decisions", "Regles J, K i L de D21"),
        "informe": (
            "tfm_aml.models.decisions_gnn",
            "informe",
            "Informe del protocol amb l'E2, e4_s6, l'E4b de referència i l'E5",
        ),
    },
    "bloc8": {
        "ports": ("tfm_aml.models.e6", "ports_tasca", "Numeració de ports estricta de les arestes"),
        "comprova": (
            "tfm_aml.models.e6",
            "comprova",
            "Proves de fuita de l'E6 amb les dades reals",
        ),
        "pilot": ("tfm_aml.models.e6", "pilot", "Durada de l'E6 i de l'E5 i projecció del cost"),
        "e6": ("tfm_aml.models.e6", "e6", "E6 (Multi-GNN) amb la graella de D22 i cinc llavors"),
        "e5b": (
            "tfm_aml.models.e6",
            "e5b",
            "E5 amb la configuració de D21 i el límit d'èpoques de l'E6",
        ),
        "paritat-e5b": (
            "tfm_aml.models.e6",
            "paritat_e5b",
            "L'e5b reprodueix l'historial de l'E5 a les èpoques comunes",
        ),
        "decisions": ("tfm_aml.models.decisions_gnn", "decisions_d22", "Regles N a Q de D22"),
        "informe": (
            "tfm_aml.models.decisions_gnn",
            "informe_d22",
            "Informe del protocol amb e4_s6, l'E4b, l'E5, l'e5b i l'E6",
        ),
        "ablacions": (
            "tfm_aml.models.complements_e6",
            "ablacions",
            "L'E6 sense cada adaptació (D23), llavor 0",
        ),
        "combina": (
            "tfm_aml.models.complements_e6",
            "combina",
            "Combinacions de l'E6 amb e4_s6 i amb l'E4b (D23)",
        ),
        "decisions-8c": ("tfm_aml.models.complements_e6", "decisions", "Regles T a W de D23"),
        "informe-8c": (
            "tfm_aml.models.complements_e6",
            "informe",
            "Informe del protocol amb les combinacions i les ablacions",
        ),
        "errors": (
            "tfm_aml.models.analisi_errors",
            "errors",
            "Anàlisi d'errors (D24): sense tipologia, sostre, mecanismes i formats",
        ),
        "cost": (
            "tfm_aml.models.cost_models",
            "cost",
            "Cost d'un ajust, de la cerca i de la puntuació de cada model (D24)",
        ),
    },
    "bloc9": {
        "reconstrueix": (
            "tfm_aml.models.reconstruccio_gnn",
            "reconstrueix",
            "Torna a entrenar l'E5 i l'E6 de la llavor 0, comprova la paritat i desa els pesos",
        ),
        "explica": (
            "tfm_aml.models.explicacions",
            "explica",
            "Explicacions i proves de pertorbació de les alertes (D25)",
        ),
        "informe": (
            "tfm_aml.models.explicacions",
            "informe_tasca",
            "Regles AC i AD i descriptius de l'explicabilitat (D25)",
        ),
    },
    "bloc10": {
        "paquet": (
            "tfm_aml.plataforma.paquet",
            "paquet",
            "Desa e4_s6, l'E6 i comb_s6_e6 del plec F3 per a la plataforma (D26)",
        ),
        "replica": (
            "tfm_aml.plataforma.replica",
            "replica",
            "Rèplica en flux del plec F3: paritat i latència per model (D26)",
        ),
        "sistema": (
            "tfm_aml.plataforma.sistema",
            "sistema",
            "Sistema complet: regles, patrons injectats, base de dades i avaluació (D27)",
        ),
        "directe": (
            "tfm_aml.plataforma.directe",
            "directe",
            "La plataforma en marxa amb el quadre de comandament al navegador (D27)",
        ),
        "quadre": (
            "tfm_aml.plataforma.quadre",
            "quadre",
            "Serveix el quadre de comandament d'una execució ja feta",
        ),
    },
}


def llista_tasques() -> str:
    """Text amb totes les tasques, una per línia."""
    linies = ["Tasques disponibles (python -m tfm_aml <bloc> <tasca>):"]
    for bloc, tasques in TASQUES.items():
        for nom, (_, _, descripcio) in tasques.items():
            linies.append(f"  {bloc} {nom}: {descripcio}")
    return "\n".join(linies)


def main(arguments: Optional[list[str]] = None) -> int:
    """Executa la tasca indicada als arguments i retorna el codi de sortida."""
    arguments = sys.argv[1:] if arguments is None else arguments
    missatges.prepara_consola()
    if len(arguments) < 2:
        print(llista_tasques())
        return 0 if not arguments else 2
    bloc, tasca, resta = arguments[0], arguments[1], arguments[2:]
    if bloc not in TASQUES or tasca not in TASQUES[bloc]:
        print(f"No existeix la tasca «{bloc} {tasca}».")
        print(llista_tasques())
        return 2
    modul, funcio, _ = TASQUES[bloc][tasca]
    missatges.configura(tasca=f"{bloc}-{tasca}")
    return int(getattr(importlib.import_module(modul), funcio)(resta) or 0)
