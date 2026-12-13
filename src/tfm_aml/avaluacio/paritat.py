"""Bloc 3: paritat amb el projecte antic.

Bloc 3a:
1. Decisions del protocol (tram final, arrencada, variables excloses, pressupost i talls): R1.
2. Variables mínimes, valor a valor: R1.
3. Particions de l'ablació (mides, positius i alertes de cada esquema i llavor): R1, perquè no
   depenen del model.
4. AP estandarditzada honesta de cada esquema: regla del soroll R2, perquè els models nous
   s'entrenen a la GPU. El nombre d'arbres calibrat es mostra com a informació.
5. Tasca a part, «bloc3 diagnostic-cpu»: torna a entrenar S1 amb la llavor 0 a la CPU, amb els
   arbres antics, i compara les puntuacions una a una amb les antigues (diagnòstic de R3).

Bloc 3b (R1, sense cap model):
6. Taula descriptiva dels plecs: files, positius, prevalences, alertes i tipologies de la prova.
7. Protocol congelat: talls dels plecs, prevalences de referència, alertes per finestra i
   paràmetres dels llindars i del bootstrap.

Bloc 3c:
8. Referències ach i random: les puntuacions, els llindars i totes les mètriques, amb els seus
   intervals de bootstrap, han de ser idèntics (R1), perquè no depenen de cap entrenament.
9. xgb_mini: regla del soroll (R2) sobre l'AP estandarditzada mitjana de les tres llavors.
10. «bloc3 diagnostic-cpu» també torna a entrenar xgb_mini al plec F1 amb la llavor 0 a la CPU i
    en compara les puntuacions amb les antigues.
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.ablacio import (
    ETIQUETES,
    RUTA_ABLACIO,
    llegeix_resultats,
    nou_model,
    puntua,
    referencies_prova,
)
from tfm_aml.avaluacio.context import construeix_context
from tfm_aml.avaluacio.esquemes import particio_esquema
from tfm_aml.avaluacio.ordenacio import Ordenacio
from tfm_aml.avaluacio.protocol import carrega_protocol
from tfm_aml.configuracio import ruta_antic
from tfm_aml.paritat import Resultat, compara_diccionaris, compara_taules
from tfm_aml.variables.minimes import RUTA_VARIABLES_MINIMES

registre = missatges.obte(__name__)

ETIQUETES_ANTIGUES = {
    "arrencada24": "bi24",
    "arrencada0": "bi0",
    "arrencada48": "bi48",
    "sense_dreceres": "no_shortcuts",
    "sense_hora": "no_tod",
}
COLUMNES_MINIMES = {
    "tx_id": "id_transaccio",
    "log_amt": "g1_log_import",
    "fmt_code": "g1_format",
    "cur_paid_code": "g1_moneda_pagada",
    "cross_cur": "g1_moneda_diferent",
    "same_bank": "g1_mateix_banc",
    "self_loop": "g1_autobucle",
    "tod_sin": "g1_hora_sin",
    "tod_cos": "g1_hora_cos",
    **{
        f"{rol_antic}_{sentit_antic}_{finestra}": f"g2_{rol}_{sentit}_{finestra}"
        for finestra in ("1h", "24h")
        for rol_antic, rol in (("src", "origen"), ("dst", "desti"))
        for sentit_antic, sentit in (("n_out", "sortides"), ("n_in", "entrades"))
    },
}
PREFIXOS = {"int": "interna", "core": "prova_nucli", "full": "prova_completa"}
CLAUS_PARTICIO = {
    "burn": "arrencada",
    "n_train": "n_entrenament",
    "pos_train": "positius_entrenament",
    "prev_train": "prevalenca_entrenament",
    "n_val": "n_validacio",
    "pos_val": "positius_validacio",
    "prev_val": "prevalenca_validacio",
    **{
        f"{antic}_{clau_antiga}": f"{nou}_{clau_nova}"
        for antic, nou in PREFIXOS.items()
        for clau_antiga, clau_nova in (
            ("n", "n"),
            ("pos", "positius"),
            ("prev", "prevalenca"),
            ("pos_typed", "positius_amb_intent"),
        )
    },
    **{
        f"{antic}_k{b}": f"{nou}_k{b}"
        for antic, nou in (("int", "interna"), ("core", "prova_nucli"))
        for b in (240, 500, 1000, 2000)
    },
}
Estat = tuple[str, str]


def estat(resultat: Resultat) -> Estat:
    return ("OK" if resultat[0] else "ERROR"), resultat[1]


def compara_decisions(antic: Path) -> Estat:
    vell = yaml.safe_load((antic / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    nou = carrega_protocol()
    politiques = {
        "keep_all": "mantenir_tot",
        "trim": "retallar",
        "report_both": "informar_de_tots_dos",
    }
    comparable_vell = {
        "tall": vell["tail"]["t_cliff"],
        "politica": politiques[vell["tail"]["policy"]],
        "minim_hora_nucli": vell["tail"]["min_tx_per_hour_core"],
        "arrencada": vell["burn_in"]["hours"],
        "excloses": ["dia_setmana" if v == "dow" else v for v in vell["features"]["excluded"]],
        "alertes_dia": vell["budget"]["alerts_per_day"],
        "graella": vell["budget"]["grid"],
        "final_entrenament": str(vell["split"]["t_train_end"]),
        "final_validacio": str(vell["split"]["t_val_end"]),
    }
    comparable_nou = {
        "tall": nou["tram_final"]["tall"],
        "politica": nou["tram_final"]["politica"],
        "minim_hora_nucli": nou["tram_final"]["minim_transaccions_hora_nucli"],
        "arrencada": nou["arrencada"]["hores"],
        "excloses": nou["variables"]["excloses"],
        "alertes_dia": nou["pressupost"]["alertes_dia"],
        "graella": nou["pressupost"]["graella"],
        "final_entrenament": nou["particio_cronologica"]["final_entrenament"],
        "final_validacio": nou["particio_cronologica"]["final_validacio"],
    }
    return estat(compara_diccionaris(comparable_nou, comparable_vell, {}))


def compara_variables(antic: Path) -> Estat:
    vella = pl.read_parquet(antic / "data" / "processed" / "features_mini.parquet")
    nova = pl.read_parquet(RUTA_VARIABLES_MINIMES)
    return estat(compara_taules(nova, vella.select(list(COLUMNES_MINIMES)), COLUMNES_MINIMES))


def resultats_antics(antic: Path, etiqueta: str) -> list[dict]:
    carpeta = antic / "reports" / "split_ablation" / ETIQUETES_ANTIGUES[etiqueta]
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(carpeta.glob("S*_s*.json"))]


def compara_particions(antic: Path, etiqueta: str) -> Estat:
    vells = {(r["scheme"], r["seed"]): r for r in resultats_antics(antic, etiqueta)}
    nous = {(r["esquema"], r["llavor"]): r for r in llegeix_resultats(etiqueta).to_dicts()}
    if set(vells) != set(nous):
        return "ERROR", f"esquemes i llavors diferents ({sorted(set(vells) ^ set(nous))})"
    errors = []
    for clau, vell in vells.items():
        comparable_vell = {nou: vell[antic_] for antic_, nou in CLAUS_PARTICIO.items()}
        comparable_nou = {nou: nous[clau][nou] for nou in CLAUS_PARTICIO.values()}
        correcte, detall = compara_diccionaris(comparable_nou, comparable_vell, {})
        if not correcte:
            errors.append(f"{clau[0]} llavor {clau[1]}: {detall}")
    if errors:
        return "ERROR", "; ".join(errors[:3])
    return "OK", f"{len(vells)} particions amb {len(CLAUS_PARTICIO)} recomptes idèntics"


def compara_arbres(antic: Path, etiqueta: str) -> Estat:
    carpeta = antic / "reports" / "split_ablation" / ETIQUETES_ANTIGUES[etiqueta]
    vell = json.loads((carpeta / "calibration.json").read_text(encoding="utf-8"))["n_trees"]
    nou = json.loads((RUTA_ABLACIO / etiqueta / "calibratge.json").read_text(encoding="utf-8"))
    if nou["n_arbres"] == vell:
        return "OK", f"{vell} arbres als dos projectes ({nou['dispositiu']})"
    return "AVÍS", f"{nou['n_arbres']} arbres ({nou['dispositiu']}) i {vell} a l'antic (CPU)"


def soroll(valors: list[float]) -> float:
    return float(max(valors) - min(valors))


def compara_soroll(antic: Path, etiqueta: str) -> list[tuple[str, Estat]]:
    """Regla R2 de D0 per a l'AP estandarditzada honesta de cada esquema."""
    vells, nous = {}, {}
    for r in resultats_antics(antic, etiqueta):
        vells.setdefault(r["scheme"], []).append(r["core_ap_std"])
    for r in llegeix_resultats(etiqueta).to_dicts():
        nous.setdefault(r["esquema"], []).append(r["prova_nucli_ap_std"])
    resultats = []
    for esquema in sorted(set(nous).intersection(vells)):
        diferencia = float(np.mean(nous[esquema]) - np.mean(vells[esquema]))
        llindar = max(soroll(nous[esquema]), soroll(vells[esquema]))
        detall = (
            f"AP std nova {np.mean(nous[esquema]):.4f}, antiga {np.mean(vells[esquema]):.4f}, "
            f"diferència {diferencia:+.4f}, soroll {llindar:.4f}"
        )
        resultats.append(
            (
                f"{etiqueta} {esquema} (R2)",
                ("OK" if abs(diferencia) <= llindar else "ERROR", detall),
            )
        )
    return resultats


def columna_plecs(antiga: str) -> str:
    """Nom nou d'una columna de fold_table.csv (train_rows passa a entrenament_files...)."""
    parts = {"train": "entrenament", "val": "validacio", "test": "prova"}
    columnes = {
        "fold": "plec",
        "test_pos_typed": "prova_positius_amb_intent",
        "test_pos_ach": "prova_positius_ach",
    }
    if antiga in columnes:
        return columnes[antiga]
    if antiga.startswith("test_typ_"):
        return "prova_tipologia_" + antiga[len("test_typ_") :]
    part, resta = antiga.split("_", 1)
    sufixos = {"rows": "files", "pos": "positius", "prev": "prevalenca", "k240": "k240"}
    return f"{parts[part]}_{sufixos[resta]}"


def compara_taula_plecs(antic: Path) -> Estat:
    from tfm_aml.avaluacio.protocol import RUTA_INFORMES_PROTOCOL

    fitxer = RUTA_INFORMES_PROTOCOL / "taula_plecs.csv"
    if not fitxer.exists():
        return "ERROR", "falta la taula de plecs: executa «bloc3 descriu-plecs»"
    vella = pl.read_csv(antic / "reports" / "protocol" / "fold_table.csv")
    nova = pl.read_csv(fitxer)
    return estat(compara_taules(nova, vella, {c: columna_plecs(c) for c in vella.columns}))


def compara_protocol_congelat(antic: Path) -> Estat:
    vell = yaml.safe_load((antic / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    nou = carrega_protocol()
    if not nou.get("congelat"):
        return "ERROR", "el protocol encara no està congelat: executa «bloc3 congela-protocol»"
    talls = ("final_entrenament", "final_validacio", "final_prova")
    antics = ("train_end", "val_end", "test_end")
    comparable_vell = {
        "origen": vell["folds"]["origin"],
        "inici_entrenament": vell["folds"]["train_start"],
        "hores": [vell["folds"]["val_hours"], vell["folds"]["test_hours"]],
        "minim_positius": [vell["folds"]["min_positives"][k] for k in ("train", "val", "test")],
        "talls": [[c["name"], *[c[k] for k in antics]] for c in vell["folds"]["cuts"]],
        "pi_ref": vell["reference"]["pi_ref"],
        "pi_ref_ach": vell["reference"]["pi_ref_ach"],
        "alertes": {
            k: [v["val"], v["test"]] for k, v in vell["budget"]["alerts_per_window"].items()
        },
        "raons_cost": vell["threshold"]["cost_ratios"],
        "bootstrap": [
            vell["bootstrap"][k] for k in ("n_boot", "ci_level", "seed", "neg_block_hours")
        ],
    }
    plecs, alertes = nou["plecs"], nou["pressupost"]["alertes_per_finestra"]
    comparable_nou = {
        "origen": plecs["origen"],
        "inici_entrenament": plecs["inici_entrenament"],
        "hores": [plecs["hores_validacio"], plecs["hores_prova"]],
        "minim_positius": [
            plecs["minim_positius"][k] for k in ("entrenament", "validacio", "prova")
        ],
        "talls": [[c["nom"], *[c[k] for k in talls]] for c in plecs["talls"]],
        "pi_ref": nou["referencia"]["pi_ref"],
        "pi_ref_ach": nou["referencia"]["pi_ref_ach"],
        "alertes": {k: [v["validacio"], v["prova"]] for k, v in alertes.items()},
        "raons_cost": nou["llindars"]["raons_cost"],
        "bootstrap": [
            nou["bootstrap"][k] for k in ("repliques", "nivell", "llavor", "hores_bloc_negatius")
        ],
    }
    return estat(compara_diccionaris(comparable_nou, comparable_vell, {}))


METRIQUES_PROTOCOL = {
    "pos": "positius",
    "prev": "prevalenca",
    "npos_typed": "positius_amb_intent",
    "npos_untyped": "positius_sense_intent",
    "thrk_alerts_day": "llindar_capacitat_alertes_dia",
    "thrk_prec": "llindar_capacitat_precisio",
    "thrk_rec": "llindar_capacitat_recall",
}
PREFIXOS_METRIQUES = [
    ("npos_typ_", "positius_tipologia_"),
    ("costk_r", "cost_capacitat_r"),
    ("costrel_r", "cost_relatiu_r"),
    ("cost_r", "cost_r"),
    ("alerts_day_r", "alertes_dia_r"),
    ("prec_r", "precisio_r"),
    ("rec_r", "recall_r"),
    ("recn", "recall_normalitzat"),
    ("prec", "precisio"),
    ("rec", "recall"),
]


def metrica_nova(antiga: str) -> str:
    """Nom nou d'una mètrica del protocol antic (rec240_typ_CYCLE passa a "
    "recall240_tipologia_CYCLE)."""
    if antiga in METRIQUES_PROTOCOL:
        return METRIQUES_PROTOCOL[antiga]
    for prefix, nou in PREFIXOS_METRIQUES:
        if antiga.startswith(prefix):
            resta = antiga[len(prefix) :]
            resta = resta.replace("_typ_", "_tipologia_").replace("_untyped", "_sense_intent")
            return nou + resta.replace("_typed", "_amb_intent")
    return antiga


def resultats_protocol(antic: Path, sufix: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    vella = pl.read_csv(antic / "reports" / "protocol" / "protocol-v1" / f"results_long{sufix}.csv")
    vella = vella.with_columns(
        pl.col("metric").map_elements(metrica_nova, return_dtype=pl.String),
        pl.col("fold").replace({"MITJANA": "mitjana"}),
    ).rename(
        {"fold": "plec", "metric": "metrica", "point": "punt", "lo": "inferior", "hi": "superior"}
    )
    nova = pl.read_csv(RUTA_INFORMES_PROTOCOL / ETIQUETA / f"resultats_llargs{sufix}.csv")
    return vella, nova


def compara_referencies(antic: Path, sufix: str) -> list[tuple[str, Estat]]:
    """R1 per a ach i random: punts i intervals idèntics a tots els plecs i a la mitjana."""
    vella, nova = resultats_protocol(antic, sufix)
    resultats = []
    for model in ("ach:0", "random:0"):
        claus = ["plec", "metrica"]
        a = vella.filter(pl.col("model") == model).drop("model").sort(claus)
        b = nova.filter(pl.col("model") == model).drop("model").sort(claus)
        resultats.append((f"{model} resultats{sufix or ''}", estat(compara_taules(b, a, {}))))
    return resultats


def compara_puntuacions_referencies(antic: Path) -> Estat:
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    noms = {"va": "validacio", "te": "prova", "tail": "tram"}
    errors, vectors = [], 0
    for model in ("ach", "random"):
        for plec in ("F1", "F2", "F3"):
            vell = np.load(
                antic / "data" / "processed" / "protocol" / "protocol-v1" / model / f"{plec}_s0.npz"
            )
            nou = np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model / f"{plec}_s0.npz")
            for clau_antiga in vell.files:
                vectors += 1
                if not np.array_equal(vell[clau_antiga], nou[noms[clau_antiga]]):
                    errors.append(f"{model} {plec} {noms[clau_antiga]}")
            info_vell = json.loads(
                (
                    antic / "reports" / "protocol" / "protocol-v1" / model / f"{plec}_s0.json"
                ).read_text(encoding="utf-8")
            )
            info_nou = json.loads(
                (RUTA_INFORMES_PROTOCOL / ETIQUETA / model / f"{plec}_s0.json").read_text(
                    encoding="utf-8"
                )
            )
            if info_vell["thresholds"] != info_nou["llindars"]:
                errors.append(f"{model} {plec} llindars")
    if errors:
        return "ERROR", "diferents: " + ", ".join(errors)
    return "OK", f"{vectors} vectors de puntuacions i 6 jocs de llindars idèntics"


def compara_xgb_mini(antic: Path) -> Estat:
    """R2 per a xgb_mini: AP estandarditzada mitjana entre plecs de cada llavor."""
    vella, nova = resultats_protocol(antic, "")

    def valors(taula: pl.DataFrame) -> list[float]:
        files = taula.filter(
            pl.col("model").str.starts_with("xgb_mini")
            & (pl.col("plec") == "mitjana")
            & (pl.col("metrica") == "ap_std")
        ).sort("model")
        return files["punt"].to_list()

    vells, nous = valors(vella), valors(nova)
    if len(vells) != len(nous) or not nous:
        return "ERROR", f"llavors diferents ({len(nous)} i {len(vells)})"
    diferencia = float(np.mean(nous) - np.mean(vells))
    llindar = max(soroll(nous), soroll(vells))
    detall = (
        f"AP std nova {np.mean(nous):.4f}, antiga {np.mean(vells):.4f}, diferència "
        f"{diferencia:+.4f}, soroll {llindar:.4f}"
    )
    return ("OK" if abs(diferencia) <= llindar else "ERROR"), detall


def comprovacions_protocol_executat(antic: Path) -> list[tuple[str, Estat]]:
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    if not (RUTA_INFORMES_PROTOCOL / ETIQUETA / "resultats_llargs.csv").exists():
        return [("Bloc 3c", ("ERROR", "falta l'informe del protocol: executa «bloc3 referencies»"))]
    resultats = [("Puntuacions i llindars de ach i random", compara_puntuacions_referencies(antic))]
    resultats += compara_referencies(antic, "")
    if (RUTA_INFORMES_PROTOCOL / ETIQUETA / "resultats_llargs_blk6.csv").exists():
        resultats += compara_referencies(antic, "_blk6")
    resultats.append(("xgb_mini (R2)", compara_xgb_mini(antic)))
    return resultats


def paritat(arguments: list[str]) -> int:
    """Tasca «bloc3 paritat»: compara el Bloc 3 amb el projecte antic."""
    antic = ruta_antic()
    comprovacions = [
        ("Decisions del protocol", compara_decisions(antic)),
        ("Variables mínimes", compara_variables(antic)),
    ]
    for etiqueta in ETIQUETES:
        comprovacions.append((f"{etiqueta}: particions", compara_particions(antic, etiqueta)))
        comprovacions.append((f"{etiqueta}: arbres calibrats", compara_arbres(antic, etiqueta)))
        comprovacions.extend(compara_soroll(antic, etiqueta))
    comprovacions.append(("Taula de plecs", compara_taula_plecs(antic)))
    comprovacions.append(("Protocol congelat", compara_protocol_congelat(antic)))
    comprovacions.extend(comprovacions_protocol_executat(antic))
    recompte = {"OK": 0, "AVÍS": 0, "ERROR": 0}
    for nom, (resultat, detall) in comprovacions:
        recompte[resultat] += 1
        registre.info(f"[{resultat}] {nom}: {detall}")
    registre.info(
        f"Comprovacions: {recompte['OK']} OK, {recompte['AVÍS']} avisos, "
        f"{recompte['ERROR']} errors."
    )
    if recompte["ERROR"]:
        registre.info(
            "Regla R4: cal aturar-se i identificar la causa (R3: «bloc3 diagnostic-cpu»)."
        )
    return 1 if recompte["ERROR"] else 0


def informa_diagnostic(titol: str, noves: np.ndarray, antigues: np.ndarray, y, pi: float) -> None:
    diferencia = float(np.max(np.abs(noves.astype(np.float64) - antigues.astype(np.float64))))
    ap_nova = Ordenacio(noves.astype(np.float64), y).ap(pi)
    ap_antiga = Ordenacio(antigues.astype(np.float64), y).ap(pi)
    resultat = "OK" if diferencia <= 1e-6 else "AVÍS"
    registre.info(
        f"[{resultat}] {titol}: diferència màxima entre puntuacions {diferencia:.2e}; "
        f"AP std nova {ap_nova:.6f}, antiga {ap_antiga:.6f}"
    )


def diagnostic_ablacio(antic: Path) -> None:
    """S1 de l'ablació amb la llavor 0 a la CPU i els arbres calibrats antics."""
    carpeta = antic / "reports" / "split_ablation" / "bi24"
    arbres = json.loads((carpeta / "calibration.json").read_text(encoding="utf-8"))["n_trees"]
    antigues = np.load(antic / "data" / "processed" / "split_ablation" / "bi24" / "core_S1_s0.npy")
    ctx = construeix_context()
    ref = referencies_prova(ctx)
    entrenament, _ = particio_esquema("S1", 0, ctx, 0.0)
    model = nou_model(ctx.y[entrenament], 0, arbres, "cpu")
    inici = time.perf_counter()
    model.fit(ctx.x[entrenament], ctx.y[entrenament], verbose=False)
    segons = time.perf_counter() - inici
    noves = puntua(model, ctx.x[ref["nucli"]]).astype(np.float32)
    titol = f"Ablació S1 llavor 0 a la CPU amb {arbres} arbres ({segons:.0f} s)"
    informa_diagnostic(titol, noves, antigues, ctx.y[ref["nucli"]], ref["pi_nucli"])


def diagnostic_protocol(antic: Path) -> None:
    """xgb_mini al plec F1 amb la llavor 0 a la CPU i la parada anticipada del protocol."""
    from tfm_aml.avaluacio.execucio import puntua_xgb
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat

    fitxer = antic / "data" / "processed" / "protocol" / "protocol-v1" / "xgb_mini" / "F1_s0.npz"
    if not fitxer.exists():
        registre.info(f"[AVÍS] No es troben les puntuacions antigues de xgb_mini ({fitxer}).")
        return
    protocol = protocol_congelat()
    ctx = construeix_context()
    plec = fes_plecs(ctx.hores, protocol)[0]
    inici = time.perf_counter()
    _, s_prova, _, info = puntua_xgb(ctx, plec, 0, None, "cpu")
    segons = time.perf_counter() - inici
    titol = f"Protocol xgb_mini F1 llavor 0 a la CPU, {info['n_arbres']} arbres ({segons:.0f} s)"
    pi = float(protocol["referencia"]["pi_ref"])
    informa_diagnostic(
        titol, s_prova.astype(np.float32), np.load(fitxer)["te"], ctx.y[plec.prova], pi
    )


def diagnostic_cpu(arguments: list[str]) -> int:
    """Tasca «bloc3 diagnostic-cpu»: torna a entrenar a la CPU i compara amb les puntuacions "
    "antigues."""
    from tfm_aml.avaluacio.protocol import carrega_protocol as protocol_actual

    antic = ruta_antic()
    diagnostic_ablacio(antic)
    if protocol_actual().get("congelat"):
        diagnostic_protocol(antic)
    return 0
