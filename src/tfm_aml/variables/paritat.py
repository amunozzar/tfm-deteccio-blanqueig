"""Bloc 4: paritat amb el projecte antic (blocs 6 i 7 antics).

Bloc 4a (R1 excepte els models de la prova de fuita):
1. Experiment de finestres: admissibilitat, separació univariant de cada variable, rellevància,
   redundància, cobertura dels plecs i selecció (configs/features.yaml antic).
2. Matriu de variables, valor a valor (features_f.parquet antic).
3. Famílies de variables i seccions de l'especificació (grup 3, famílies i matriu).
4. Proves de fuita: comprovació estàtica, truncament, cribratge univariant i PSI (R1). Els lifts
   dels models (real, etiqueta barrejada i variables mínimes) depenen de l'entrenament: si la
   tasca s'ha executat a la GPU es mostren com a [AVÍS] amb la diferència; amb «bloc4 fuites
   --dispositiu cpu» han de coincidir (R1 amb la tolerància de 1e-6 de les mètriques).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.configuracio import ruta_antic
from tfm_aml.paritat import Resultat, compara_taules, diferencies_valors
from tfm_aml.variables import especificacio, matriu
from tfm_aml.variables.comportament import HORES_FINESTRA
from tfm_aml.variables.finestres import RUTA_VARIABLES
from tfm_aml.variables.fuites import LIFT_NUL_MAXIM, QUOCIENT_SOSTRE, RUTA_FUITES

registre = missatges.obte(__name__)

TOLERANCIA_MODELS = 1e-6
NOMS_GRUP1 = {
    "log_amt": "g1_log_import",
    "fmt_code": "g1_format",
    "cur_paid_code": "g1_moneda_pagada",
    "cross_cur": "g1_moneda_diferent",
    "same_bank": "g1_mateix_banc",
    "self_loop": "g1_autobucle",
    "tod_sin": "g1_hora_sin",
    "tod_cos": "g1_hora_cos",
    "amt_is_round": "g1_import_rodo",
    "log_amt_gap": "g1_log_diferencia_import",
}
ROLS = {"src": "origen", "dst": "desti"}
ESTADISTICS = {
    "n_out": "sortides",
    "n_in": "entrades",
    "amt_out": "import_sortides",
    "amt_in": "import_entrades",
    "new_cp": "contraparts_noves",
    "gap_prev": "recencia",
}
NOMS_GRUP3 = {
    "g3_pair_n": "g3_parella_n",
    "g3_pair_gap": "g3_parella_recencia",
    "g3_rev_n": "g3_inversa_n",
    "g3_rev_gap": "g3_inversa_recencia",
    "g3_cyc2_24h": "g3_cicles2_24h",
    "g3_cyc3_24h": "g3_cicles3_24h",
    "g3_fanout2_24h": "g3_abanic_sortida2_24h",
    "g3_fanin2_24h": "g3_abanic_entrada2_24h",
}
FAMILIES = {
    "g1_relacio_compte": "g1_relacio_comptes",
    **{
        f"g2_{v}_{e}": f"g2_{n}_{e}"
        for v, n in ROLS.items()
        for e in ("volum", "import", "novetat", "recencia")
    },
}


def noms_grup2() -> dict[str, str]:
    noms = {}
    for vell, nou in ROLS.items():
        noms[f"{vell}_gap_prev"] = f"g2_{nou}_recencia"
        for finestra in HORES_FINESTRA:
            for e_vell, e_nou in ESTADISTICS.items():
                noms[f"{vell}_{e_vell}_{finestra}"] = f"g2_{nou}_{e_nou}_{finestra}"
    return noms


NOMS = {"tx_id": "id_transaccio", **NOMS_GRUP1, **noms_grup2(), **NOMS_GRUP3}


def nom_nou(nom: Any) -> Any:
    return NOMS.get(nom, nom)


def tradueix(taula: pl.DataFrame, columnes: dict[str, dict]) -> pl.DataFrame:
    """Substitueix els valors antics de les columnes indicades pels nous."""
    return taula.with_columns(
        [
            pl.col(c).replace_strict(valors, default=pl.col(c), return_dtype=pl.String)
            for c, valors in columnes.items()
            if c in taula.columns
        ]
    )


def llegeix_csv(ruta: Path) -> pl.DataFrame:
    return pl.read_csv(ruta, infer_schema_length=None)


def compara_csv(antic: Path, nou: Path, columnes: dict[str, str], valors=None) -> Resultat:
    """Compara dos CSV fila a fila, amb els noms de columna i, si cal, els valors traduïts."""
    for ruta in (antic, nou):
        if not ruta.exists():
            return False, f"falta el fitxer {ruta}"
    vella = tradueix(llegeix_csv(antic), valors or {})
    return compara_taules(llegeix_csv(nou), vella, columnes)


# Experiment de finestres


def compara_finestres(antic: Path) -> list[tuple[str, Resultat]]:
    vella, nova = antic / "reports" / "features", RUTA_VARIABLES
    noms_variables = {
        "feature": NOMS,
        "window": {"none": "cap"},
        "role": {**ROLS, "none": "cap"},
        "stat": {**ESTADISTICS, "none": "cap"},
    }
    return [
        (
            "Finestres: admissibilitat",
            compara_csv(
                vella / "window_admissibility.csv",
                nova / "finestres_admissibilitat.csv",
                {
                    "window": "finestra",
                    "comparable_from": "comparable_des_de",
                    "rows_train": "files_entrenament",
                    "pos_train": "positius_entrenament",
                    "rows_val": "files_validacio",
                    "pos_val": "positius_validacio",
                    "frac_rows": "fraccio_files",
                },
            ),
        ),
        (
            "Finestres: separació univariant",
            compara_csv(
                vella / "window_features.csv",
                nova / "finestres_variables.csv",
                {
                    "feature": "variable",
                    "window": "finestra",
                    "role": "rol",
                    "stat": "estadistic",
                    "sign": "signe",
                    "auc_tr": "auc_entrenament",
                    "auc_va": "auc_validacio",
                    "auc_va_h1": "auc_validacio_m1",
                    "auc_va_h2": "auc_validacio_m2",
                    "ap_va": "ap_validacio",
                    "lift_va": "lift_validacio",
                    "nonzero_va": "no_zero_validacio",
                },
                valors=noms_variables,
            ),
        ),
        (
            "Finestres: rellevància",
            compara_csv(
                vella / "window_relevance.csv",
                nova / "finestres_rellevancia.csv",
                {
                    "window": "finestra",
                    "R_h1": "R_m1",
                    "R_h2": "R_m2",
                    "gap_tr_va": "bretxa",
                    "lift_mean": "lift_mitja",
                    "flips": "inversions",
                    "n_features": "n_variables",
                },
            ),
        ),
        (
            "Finestres: redundància",
            compara_csv(
                vella / "window_pairs.csv",
                nova / "finestres_parelles.csv",
                {"rho_mean": "rho_mitjana", "rho_min": "rho_minima", "rho_max": "rho_maxima"},
            ),
        ),
        (
            "Finestres: cobertura dels plecs",
            compara_csv(
                vella / "window_fold_coverage.csv",
                nova / "finestres_cobertura_plecs.csv",
                {"fold": "plec"},
            ),
        ),
    ]


def resultat_diferencies(diferencies: list[str], descripcio: str) -> Resultat:
    if diferencies:
        return False, "; ".join(diferencies[:5])
    return True, descripcio


def compara_seleccio(antiga: dict, nova: dict) -> Resultat:
    g2v, g2n = antiga["group2"], nova["grup2"]
    sv, sn = antiga["selection"], nova["seleccio"]
    vell = {
        "candidates": g2v["candidate_windows"],
        "admissibles": g2v["admissible_windows"],
        "finestres": g2v["windows"],
        "hores_historia": g2v["history_hours_needed"],
        "tau": sv["tau"],
        "alternativa": sv["fallback_used"],
        "comu_des_de": sv["common_subset_from"],
        "dades_fins_a": sv["data_until"],
        "dades": [
            sv["data"][k]
            for k in (
                "rows_selection",
                "rows_common",
                "rows_train",
                "rows_val",
                "pos_train",
                "pos_val",
            )
        ],
        "rellevancia": sv["relevance"],
        "sensibilitat": sv["sensitivity"],
        "cobertura": sv["train_time_coverage_of_longest"],
    }
    nou = {
        "candidates": g2n["finestres_candidates"],
        "admissibles": g2n["finestres_admissibles"],
        "finestres": g2n["finestres"],
        "hores_historia": g2n["hores_historia"],
        "tau": sn["tau"],
        "alternativa": sn["alternativa"],
        "comu_des_de": sn["subconjunt_comu_des_de"],
        "dades_fins_a": sn["dades_fins_a"],
        "dades": [
            sn["dades"][k]
            for k in (
                "files_seleccio",
                "files_comunes",
                "files_entrenament",
                "files_validacio",
                "positius_entrenament",
                "positius_validacio",
            )
        ],
        "rellevancia": sn["rellevancia"],
        "sensibilitat": sn["sensibilitat"],
        "cobertura": sn["cobertura_entrenament_finestra_mes_llarga"],
    }
    diferencies = diferencies_valors(nou, vell, "", 1e-9)
    return resultat_diferencies(diferencies, f"finestres triades {g2n['finestres']}")


def compara_seccions(antiga: dict, nova: dict) -> Resultat:
    """Grup 3, famílies i matriu de l'especificació."""
    g3v, g3n = antiga.get("group3"), nova.get("grup3")
    if g3v is None or g3n is None:
        return False, "falta la secció del grup 3 (cal executar la construcció de la matriu)"
    vell = {
        "grup1": [nom_nou(n) for n in antiga["group1"]],
        "grup3": [
            g3v["decision"],
            g3v["window"],
            g3v["cap"],
            g3v["history_hours_needed"],
            [nom_nou(n) for n in g3v["features"]],
        ],
        "families": {
            FAMILIES.get(f, f): [nom_nou(n) for n in v] for f, v in antiga["families"].items()
        },
        "matriu": [
            antiga["matrix"]["rows"],
            antiga["matrix"]["n_features"],
            antiga["matrix"]["dtype"],
            [nom_nou(n) for n in antiga["matrix"]["columns"]],
            sorted(nom_nou(n) for n in antiga["matrix"]["nan_allowed"]),
        ],
    }
    nou = {
        "grup1": nova["grup1"],
        "grup3": [
            g3n["decisio"],
            g3n["finestra"],
            g3n["tope"],
            g3n["hores_historia"],
            g3n["variables"],
        ],
        "families": nova["families"],
        "matriu": [
            nova["matriu"]["files"],
            nova["matriu"]["variables"],
            nova["matriu"]["tipus"],
            nova["matriu"]["columnes"],
            sorted(nova["matriu"]["nan_permes"]),
        ],
    }
    diferencies = diferencies_valors(nou, vell, "", 1e-9)
    if not diferencies and list(nou["families"]) != list(vell["families"]):
        diferencies = ["l'ordre de les famílies no coincideix"]
    return resultat_diferencies(
        diferencies,
        f"{len(nou['families'])} famílies i {nou['matriu'][1]} columnes en el mateix ordre",
    )


def compara_matriu(antic: Path) -> Resultat:
    ruta_antiga = antic / "data" / "processed" / "features_f.parquet"
    if not ruta_antiga.exists() or not matriu.RUTA_MATRIU.exists():
        return False, "falta la matriu antiga o la nova"
    return compara_taules(pl.read_parquet(matriu.RUTA_MATRIU), pl.read_parquet(ruta_antiga), NOMS)


def compara_families(antic: Path) -> Resultat:
    vella = tradueix(
        llegeix_csv(antic / "reports" / "features" / "feature_families.csv").drop("description"),
        {"feature": NOMS, "family": FAMILIES},
    )
    nova = llegeix_csv(RUTA_VARIABLES / "families.csv").drop("descripcio")
    return compara_taules(
        nova,
        vella,
        {"feature": "variable", "group": "grup", "family": "familia", "window": "finestra"},
    )


# Fuites


def compara_cribratge(antic: Path) -> Resultat:
    vella = tradueix(
        llegeix_csv(antic / "reports" / "features" / "univariate_screen.csv"), {"feature": NOMS}
    ).rename(
        {
            "feature": "variable",
            "sign": "signe",
            "auc_tr": "auc_entrenament",
            "auc_va": "auc_validacio",
            "auc_va_h1": "auc_validacio_m1",
            "auc_va_h2": "auc_validacio_m2",
            "ap_va": "ap_validacio",
            "lift_va": "lift_validacio",
            "nonzero_va": "no_zero_validacio",
        }
    )
    nova = llegeix_csv(RUTA_VARIABLES / "cribratge_univariant.csv")
    return compara_taules(nova.sort("variable"), vella.sort("variable"), {})


def compara_psi(antic: Path) -> Resultat:
    vella = tradueix(
        llegeix_csv(antic / "reports" / "features" / "psi_screen.csv"),
        {"feature": NOMS, "family": FAMILIES},
    ).rename(
        {
            "feature": "variable",
            "family": "familia",
            "level": "nivell",
            "nan_tr": "nan_entrenament",
            "nan_va": "nan_validacio",
        }
    )
    nova = llegeix_csv(RUTA_VARIABLES / "psi.csv")
    return compara_taules(nova.sort("variable"), vella.sort("variable"), {})


def llista_nova(valors) -> list:
    return sorted(nom_nou(v) for v in valors)


def compara_informe_fuites(antic: Path) -> list[tuple[str, Resultat]]:
    vell = json.loads((antic / "reports" / "features" / "leakage.json").read_text(encoding="utf-8"))
    nou = json.loads(RUTA_FUITES.read_text(encoding="utf-8"))
    tr_v, tr_n = vell["truncation"], nou["truncament"]
    deterministes_v = {
        "variables": vell["n_features"],
        "estatica": vell["static"],
        "truncament": [tr_v["n_full"], tr_v["n_cut"], tr_v["bad"], tr_v["stored_bad"]],
        "univariant": [
            llista_nova(vell["univariate"]["fail"]),
            llista_nova(vell["univariate"]["review"]),
            llista_nova(vell["univariate"]["constant"]),
            vell["univariate"]["max_auc_va"],
            vell["univariate"]["max_lift_va"],
        ],
        "psi": [
            llista_nova(vell["psi"]["review"]),
            llista_nova(vell["psi"]["watch"]),
            vell["psi"]["max"],
        ],
        "llindars": list(vell["thresholds"].values()),
        "falles": len(vell["fails"]),
    }
    deterministes_n = {
        "variables": nou["variables"],
        "estatica": nou["estatica"],
        "truncament": [
            tr_n["files_completes"],
            tr_n["files_tallades"],
            tr_n["diferents"],
            tr_n["diferents_desada"],
        ],
        "univariant": [
            sorted(nou["univariant"]["falla"]),
            sorted(nou["univariant"]["revisar"]),
            sorted(nou["univariant"]["constants"]),
            nou["univariant"]["auc_maxima"],
            nou["univariant"]["lift_maxim"],
        ],
        "psi": [sorted(nou["psi"]["revisar"]), sorted(nou["psi"]["vigilar"]), nou["psi"]["maxim"]],
        "llindars": list(nou["llindars"].values()),
        "falles": len(nou["falles"]),
    }
    diferencies = diferencies_valors(deterministes_n, deterministes_v, "", 1e-9)
    resultats = [
        (
            "Fuites: estàtica, truncament, univariant i PSI",
            (not diferencies, "; ".join(diferencies[:5]) or "coincideixen"),
        )
    ]
    resultats.append(("Fuites: lifts dels models", compara_models(vell.get("models"), nou)))
    return resultats


def compara_models(vells, nou: dict) -> Resultat:
    nous = nou.get("models")
    if vells is None or nous is None:
        return False, "falten els resultats dels models (antics o nous)"
    parelles = [("real", vells["real"], nous["real"])]
    parelles += [
        (f"nul {i}", a, b) for i, (a, b) in enumerate(zip(vells["null"], nous["nul"], strict=False))
    ]
    parelles.append(("mínimes", vells["mini"], nous["minimes"]))
    detall = "; ".join(f"{nom} {b:.4f} (antic {a:.4f})" for nom, a, b in parelles)
    maxima = max(abs(b - a) for _, a, b in parelles)
    if len(vells["null"]) != len(nous["nul"]):
        return False, "el nombre de llavors de l'etiqueta barrejada no coincideix"
    if nou.get("dispositiu") == "cpu":
        return (maxima <= TOLERANCIA_MODELS), f"CPU, diferència màxima {maxima:.2e}: {detall}"
    # A la GPU només s'exigeix que les conclusions coincideixin: cap lift nul arriba al llindar de
    # FALLA i el sostre queda al mateix costat de QUOCIENT_SOSTRE.
    falla_vella = any(x >= LIFT_NUL_MAXIM for x in vells["null"])
    falla_nova = any(x >= LIFT_NUL_MAXIM for x in nous["nul"])
    sostre_vell = vells["real"] / vells["mini"] > QUOCIENT_SOSTRE
    sostre_nou = nous["real"] / nous["minimes"] > QUOCIENT_SOSTRE
    if falla_vella != falla_nova or sostre_vell != sostre_nou:
        return False, f"GPU, les conclusions canvien: {detall}"
    return "AVÍS", f"GPU, mateixes conclusions; diferència màxima {maxima:.4f}: {detall}"


# Tasca


def estat(resultat) -> str:
    if resultat == "AVÍS":
        return "AVÍS"
    return "OK" if resultat else "ERROR"


def paritat(arguments: list[str]) -> int:
    """Tasca «bloc4 paritat»: compara el Bloc 4 amb el projecte antic."""
    antic = ruta_antic()
    especificacio_antiga = yaml.safe_load(
        (antic / "configs" / "features.yaml").read_text(encoding="utf-8")
    )
    especificacio_nova = especificacio.carrega()
    if especificacio_nova is None:
        raise SystemExit("Falta configs/variables.yaml: executa primer el Bloc 4a.")
    comprovacions = compara_finestres(antic)
    comprovacions.append(
        ("Finestres: selecció", compara_seleccio(especificacio_antiga, especificacio_nova))
    )
    comprovacions.append(("Matriu de variables", compara_matriu(antic)))
    comprovacions.append(("Famílies de variables", compara_families(antic)))
    comprovacions.append(
        (
            "Especificació: grup 3, famílies i matriu",
            compara_seccions(especificacio_antiga, especificacio_nova),
        )
    )
    comprovacions.append(("Fuites: cribratge univariant", compara_cribratge(antic)))
    comprovacions.append(("Fuites: PSI", compara_psi(antic)))
    comprovacions.extend(compara_informe_fuites(antic))
    recompte = {"OK": 0, "AVÍS": 0, "ERROR": 0}
    for nom, (resultat, detall) in comprovacions:
        marca = estat(resultat)
        recompte[marca] += 1
        registre.info(f"[{marca}] {nom}: {detall}")
    registre.info(
        f"Comprovacions: {recompte['OK']} OK, {recompte['AVÍS']} avisos, "
        f"{recompte['ERROR']} errors."
    )
    if recompte["ERROR"]:
        registre.info("Regla R4: cal aturar-se i identificar la causa.")
    return 1 if recompte["ERROR"] else 0


# Bloc 4b: microlots


CLAUS_LLAVOR = {
    "rec240": "recall240",
    "lift": "lift",
    "ap": "ap",
    "prec240": "precisio240",
    "rec1000": "recall1000",
    "n_detected": "detectats",
    "wait_mean_s": "espera_mitjana_s",
    "wait_p95_s": "espera_p95_s",
    "batch_n_batches": "lot_n",
    "batch_prev": "lot_prevalenca",
    "batch_auc": "lot_auc",
    "batch_ap": "lot_ap",
    "batch_loc": "lot_localitza",
}


def compara_flux(antic: Path) -> Resultat:
    """Paritat del flux: mateixos trams, lots i exactitud que l'antic per als delta comuns."""
    from tfm_aml.variables.flux import RUTA_MICROLOTS

    vell = json.loads(
        (antic / "reports" / "microbatch" / "parity.json").read_text(encoding="utf-8")
    )
    nou = json.loads((RUTA_MICROLOTS / "paritat_flux.json").read_text(encoding="utf-8"))
    if float(vell["span_hours"]) != float(nou["hores_tram"]):
        return False, f"trams diferents: antic {vell['span_hours']} h i nou {nou['hores_tram']} h"
    nous = {r["delta_s"]: r for r in nou["resultats"]}
    if not all(r["correcta"] for r in nou["resultats"]):
        return False, "la paritat del flux nova falla per a algun delta"
    comparats, diferencies = [], []
    for r in vell["results"]:
        d = r["delta_s"]
        if d not in nous:
            continue
        comparats.append(d)
        a, b = r, nous[d]
        if [a["rows"], a["batches"], a["features"]["exact"], a["stored_bad"]] != [
            b["files"],
            b["lots"],
            b["variables"]["exactes"],
            b["desada_dolentes"],
        ]:
            diferencies.append(f"delta {d}")
    if not comparats:
        return False, "cap delta en comú amb l'antic"
    if diferencies:
        return False, "diferències a " + ", ".join(diferencies)
    return True, (
        f"delta comuns {comparats}: mateixes files i lots, variables idèntiques; "
        f"{len(nous)} delta nous correctes"
    )


def compara_delta_meta(vell: dict, nou: dict) -> Resultat:
    mv, mn = vell["meta"], nou["meta"]
    claus = [
        ("rows", "files"),
        ("rows_train", "files_entrenament"),
        ("rows_val", "files_validacio"),
        ("pos_train", "positius_entrenament"),
        ("pos_val", "positius_validacio"),
        ("val_days", "dies_validacio"),
        ("data_until", "dades_fins_a"),
        ("typologies", "tipologies"),
        ("seeds", "llavors"),
        ("trees", "arbres"),
        ("bench_rows", "files_banc"),
    ]
    diferencies = diferencies_valors([mn[b] for _, b in claus], [mv[a] for a, _ in claus], "", 1e-9)
    return resultat_diferencies(diferencies, f"{mn['files']} files i {mn['llavors']} llavors")


def compara_delta_decisio(vell: dict, nou: dict) -> Resultat:
    dv, dn = vell["decision"], nou["decisio"]
    admissibles_v = {int(k): v for k, v in dv["admissible"].items()}
    admissibles_n = {int(k): v for k, v in dn["admissibles"].items()}
    if dv["operating"] != dn["operacio"] or admissibles_v != admissibles_n:
        return False, (
            f"la decisió canvia: antic {dv['operating']} s {admissibles_v}, "
            f"nou {dn['operacio']} s {admissibles_n}"
        )
    return True, f"delta d'operació {dn['operacio']} s i mateixos delta admissibles"


def compara_delta_soroll(vell: dict, nou: dict):
    """R2 per al recall a 240 i el lift de cada delta: la diferència de mitjanes no supera el
    soroll (rang entre llavors) més gran dels dos projectes."""
    linies, correcte = [], True
    for d, rv in vell["deltas"].items():
        rn = nou["deltas"].get(str(d), nou["deltas"].get(int(d)))
        if rn is None:
            return False, f"falta el delta {d}"
        for clau_v, clau_n in (("rec240", "recall240"), ("lift", "lift")):
            a = np.array([r[clau_v] for r in rv["per_seed"]])
            b = np.array([r[clau_n] for r in rn["per_llavor"]])
            soroll = max(np.ptp(a), np.ptp(b))
            diferencia = b.mean() - a.mean()
            correcte = correcte and abs(diferencia) <= soroll
            linies.append(f"{d} s {clau_n} {diferencia:+.4f} (soroll {soroll:.4f})")
    return correcte, "; ".join(linies)


def diferencia_llavor(nou, antic, cami: str) -> list[str]:
    """Com diferencies_valors, però dos NaN es consideren iguals."""
    if isinstance(nou, float) and isinstance(antic, float) and np.isnan(nou) and np.isnan(antic):
        return []
    return diferencies_valors(nou, antic, cami, TOLERANCIA_MODELS)


def compara_delta_cpu(vell: dict, nou: dict) -> Resultat:
    """R1 llavor a llavor (només si la tasca s'ha executat a la CPU)."""
    diferencies = []
    for d, rv in vell["deltas"].items():
        rn = nou["deltas"].get(str(d), nou["deltas"].get(int(d)))
        for i, (a, b) in enumerate(zip(rv["per_seed"], rn["per_llavor"], strict=True)):
            for clau_v, clau_n in CLAUS_LLAVOR.items():
                diferencies += diferencia_llavor(b[clau_n], a[clau_v], f"{d} s llavor {i} {clau_n}")
            for clau_v, valor in a.items():
                if clau_v.startswith(("rec240_typ_", "rec1000_typ_")):
                    clau_n = metrica_tipologia(clau_v)
                    diferencies += diferencia_llavor(b[clau_n], valor, f"{d} s llavor {i} {clau_n}")
    return resultat_diferencies(diferencies, "totes les llavors i mètriques coincideixen")


def metrica_tipologia(antiga: str) -> str:
    pressupost, tipologia = antiga[3:].split("_typ_")
    return f"recall{pressupost}_tipologia_{tipologia}"


def paritat_microlots(arguments: list[str]) -> int:
    """Tasca «bloc4 paritat-microlots»: compara el Bloc 4b amb el projecte antic."""
    from tfm_aml.variables.flux import RUTA_MICROLOTS
    from tfm_aml.variables.sensibilitat_delta import RUTA_CONFIG

    antic = ruta_antic()
    vell = json.loads(
        (antic / "reports" / "microbatch" / "delta_sensitivity.json").read_text(encoding="utf-8")
    )
    nou = json.loads((RUTA_MICROLOTS / "sensibilitat_delta.json").read_text(encoding="utf-8"))
    comprovacions = [
        ("Flux: fora de línia i servei", compara_flux(antic)),
        ("Delta: dades i disseny", compara_delta_meta(vell, nou)),
        ("Delta: decisió D9", compara_delta_decisio(vell, nou)),
    ]
    configuracio_antiga = yaml.safe_load(
        (antic / "configs" / "microbatch.yaml").read_text(encoding="utf-8")
    )
    configuracio_nova = yaml.safe_load(RUTA_CONFIG.read_text(encoding="utf-8"))
    comprovacions.append(
        (
            "Delta: configs/microlots.yaml",
            (
                configuracio_antiga["delta_s"] == configuracio_nova["delta_s"],
                f"delta {configuracio_nova['delta_s']} s "
                f"(antic {configuracio_antiga['delta_s']} s)",
            ),
        )
    )
    if nou["meta"]["dispositiu"] == "cpu":
        comprovacions.append(("Delta: mètriques per llavor (CPU)", compara_delta_cpu(vell, nou)))
    else:
        correcte, detall = compara_delta_soroll(vell, nou)
        comprovacions.append(
            ("Delta: recall a 240 i lift (GPU, regla R2)", ("AVÍS" if correcte else False, detall))
        )
    recompte = {"OK": 0, "AVÍS": 0, "ERROR": 0}
    for nom, (resultat, detall) in comprovacions:
        marca = estat(resultat)
        recompte[marca] += 1
        registre.info(f"[{marca}] {nom}: {detall}")
    registre.info(
        f"Comprovacions: {recompte['OK']} OK, {recompte['AVÍS']} avisos, "
        f"{recompte['ERROR']} errors."
    )
    if recompte["ERROR"]:
        registre.info("Regla R4: cal aturar-se i identificar la causa.")
    return 1 if recompte["ERROR"] else 0
