"""Bloc 4a: experiment de finestres del grup 2 (W entre 1 h, 6 h, 24 h, 72 h i 7 d), regla D7.

Dades: només les files anteriors al final de la validació del plec F1 (cap dada de prova de cap
plec). La regla es va fixar abans de mirar cap resultat (D7) i la tasca no s'executa si D7 no és
al registre.

Regla:
  1. Una finestra W només es jutja sobre les files on està completament observada
     (marca de temps >= origen + W).
  2. És admissible si en aquest subconjunt hi ha almenys els positius mínims del protocol a
     l'entrenament i a la validació. La de 7 d no té cap fila amb història completa abans del
     final de la validació de F1.
  3. Les finestres admissibles es comparen sobre el subconjunt comú (marca de temps >= origen +
     la més llarga admissible): cap comparació barreja files censurades i files completes.
  4. Separació univariant de cada variable: el signe es fixa a l'entrenament i l'AUC i l'AP es
     mesuren a la validació. Rellevància R(W) = mitjana de (AUC de validació amb signe - 0.5)
     sobre les deu variables de la finestra.
  5. Redundància: correlació de Spearman entre finestres sobre les variables homòlogues (mateix
     rol i estadístic), mitjana.
  6. Selecció greedy per R decreixent: s'afegeix una finestra si el valor absolut de rho és
     <= tau amb totes les ja triades, fins a 3. Si en surten menys de 2, s'hi afegeix la menys
     correlacionada (alternativa marcada). tau = 0.8 és la decisió; 0.7 i 0.9, sensibilitat.
"""

import argparse
import itertools
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

from tfm_aml import missatges
from tfm_aml.avaluacio.protocol import hora, protocol_congelat
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.registre import assegura_registrada
from tfm_aml.variables import especificacio
from tfm_aml.variables.comportament import COLUMNES_ENTRADA as COLUMNES_GRUP2
from tfm_aml.variables.comportament import (
    ESTADISTICS,
    HORES_FINESTRA,
    ROLS,
    SENSE_FINESTRA,
    comportament,
)
from tfm_aml.variables.transaccionals import GRUP1

registre = missatges.obte(__name__)

CANDIDATES = tuple(HORES_FINESTRA)
TAU = 0.8
TAU_SENSIBILITAT = (0.7, 0.9)
MAXIM_FINESTRES = 3
MINIM_FINESTRES = 2
DECISIO = "D7"
RUTA_VARIABLES = RUTA_INFORMES / "variables"
SENSE = "cap"


# Límits del plec F1


def limits(protocol: dict[str, Any]) -> dict[str, Any]:
    """Límits del plec F1 i positius mínims, llegits del protocol congelat."""
    plecs = protocol["plecs"]
    f1 = plecs["talls"][0]
    return {
        "origen": hora(plecs["origen"]),
        "inici_entrenament": hora(plecs["inici_entrenament"]),
        "final_entrenament": hora(f1["final_entrenament"]),
        "final_validacio": hora(f1["final_validacio"]),
        "minim_entrenament": int(plecs["minim_positius"]["entrenament"]),
        "minim_validacio": int(plecs["minim_positius"]["validacio"]),
    }


def cobertura_plecs(protocol: dict[str, Any], finestres=CANDIDATES) -> pl.DataFrame:
    """Fracció del temps d'entrenament de cada plec amb la finestra completament observada.

    Només fa servir les dates del protocol (cap fila ni cap etiqueta).
    """
    plecs = protocol["plecs"]
    origen, inici = hora(plecs["origen"]), hora(plecs["inici_entrenament"])
    files = []
    for tall in plecs["talls"]:
        final = hora(tall["final_entrenament"])
        fila: dict[str, Any] = {"plec": tall["nom"]}
        for f in finestres:
            des_de = max(inici, origen + timedelta(hours=HORES_FINESTRA[f]))
            fila[f] = max(0.0, (final - des_de).total_seconds()) / (final - inici).total_seconds()
        files.append(fila)
    return pl.DataFrame(files)


def admissibilitat(taula: pl.DataFrame, lim: dict, finestres=CANDIDATES) -> list[dict]:
    t = pl.col("timestamp")
    seleccio = taula.filter((t >= lim["inici_entrenament"]) & (t < lim["final_validacio"]))
    files = []
    for f in finestres:
        des_de = max(lim["origen"] + timedelta(hours=HORES_FINESTRA[f]), lim["inici_entrenament"])
        entrenament = seleccio.filter((t >= des_de) & (t < lim["final_entrenament"]))
        validacio = seleccio.filter(
            (t >= max(des_de, lim["final_entrenament"])) & (t < lim["final_validacio"])
        )
        positius_e = int(entrenament["y"].sum()) if entrenament.height else 0
        positius_v = int(validacio["y"].sum()) if validacio.height else 0
        files.append(
            {
                "finestra": f,
                "comparable_des_de": des_de,
                "files_entrenament": entrenament.height,
                "positius_entrenament": positius_e,
                "files_validacio": validacio.height,
                "positius_validacio": positius_v,
                "fraccio_files": (
                    (entrenament.height + validacio.height) / seleccio.height
                    if seleccio.height
                    else 0.0
                ),
                "admissible": (
                    positius_e >= lim["minim_entrenament"] and positius_v >= lim["minim_validacio"]
                ),
            }
        )
    return files


def calcula_variables(taula: pl.DataFrame, lim: dict, finestres) -> pl.DataFrame:
    """Variables del grup 2 de totes les files anteriors al final de la validació de F1.

    Les files de l'arrencada hi entren com a història. El futur queda fora per construcció: ni
    tan sols arriba a la funció de variables.
    """
    seleccio = taula.filter(pl.col("timestamp") < lim["final_validacio"])
    if seleccio.height == 0 or seleccio["timestamp"].max() >= lim["final_validacio"]:
        raise AssertionError("L'experiment de finestres no pot veure files posteriors a F1.")
    variables = comportament(seleccio.select(COLUMNES_GRUP2), tuple(finestres))
    return (
        seleccio.select("id_transaccio", "timestamp", "y")
        .join(variables, on="id_transaccio", how="inner")
        .sort(["timestamp", "id_transaccio"])
    )


def variables_de_finestra(finestres) -> list[tuple[str, str, str, str]]:
    """(variable, finestra, rol, estadístic) de les variables que depenen de la finestra."""
    return [
        (f"g2_{rol}_{e}_{f}", f, rol, e) for f in finestres for rol in ROLS for e in ESTADISTICS
    ]


def variables_sense_finestra() -> list[tuple[str, str, str, str]]:
    return [(f"g2_{rol}_{e}", SENSE, rol, e) for rol in ROLS for e in SENSE_FINESTRA]


# Separació univariant


def neteja(x) -> np.ndarray:
    """Substitueix els NaN de la recència (sense activitat anterior) per un valor més gran que
    qualsevol recència observada."""
    x = np.asarray(x, dtype=np.float64)
    nuls = np.isnan(x)
    if nuls.any():
        maxim = np.nanmax(x) if (~nuls).any() else 0.0
        x = np.where(nuls, maxim + 1.0, x)
    return x


def auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def avalua_variables(entrenament, validacio, variables, meitat) -> pl.DataFrame:
    """Signe fixat a l'entrenament; AUC (entrenament, validació i les dues meitats) i AP a la
    validació. «meitat» és l'instant que parteix la validació en dues meitats."""
    y_e, y_v = entrenament["y"].to_numpy(), validacio["y"].to_numpy()
    primera = (validacio["timestamp"] < meitat).to_numpy()
    prevalenca = float(y_v.mean())
    files = []
    for nom, finestra, rol, estadistic in variables:
        x_e, x_v = neteja(entrenament[nom].to_numpy()), neteja(validacio[nom].to_numpy())
        auc_e = auc(y_e, x_e)
        signe = 1.0 if auc_e >= 0.5 else -1.0
        z = signe * x_v
        ap = float(average_precision_score(y_v, z))
        files.append(
            {
                "variable": nom,
                "finestra": finestra,
                "rol": rol,
                "estadistic": estadistic,
                "signe": signe,
                "auc_entrenament": max(auc_e, 1.0 - auc_e),
                "auc_validacio": auc(y_v, z),
                "auc_validacio_m1": auc(y_v[primera], z[primera]),
                "auc_validacio_m2": auc(y_v[~primera], z[~primera]),
                "ap_validacio": ap,
                "lift_validacio": ap / prevalenca,
                "no_zero_validacio": float(np.mean(x_v != 0.0)),
            }
        )
    return pl.DataFrame(files)


def rellevancia(taula: pl.DataFrame) -> pl.DataFrame:
    amb_finestra = taula.filter(pl.col("finestra") != SENSE)
    resultat = amb_finestra.group_by("finestra").agg(
        (pl.col("auc_validacio") - 0.5).mean().alias("R"),
        (pl.col("auc_validacio_m1") - 0.5).mean().alias("R_m1"),
        (pl.col("auc_validacio_m2") - 0.5).mean().alias("R_m2"),
        (pl.col("auc_entrenament") - pl.col("auc_validacio")).mean().alias("bretxa"),
        pl.col("lift_validacio").mean().alias("lift_mitja"),
        (pl.col("auc_validacio") < 0.5).sum().alias("inversions"),
        pl.len().alias("n_variables"),
    )
    hores = pl.col("finestra").replace_strict(HORES_FINESTRA, return_dtype=pl.Int64)
    return (
        resultat.with_columns(hores.alias("hores"))
        .sort(["R", "hores"], descending=[True, False])
        .drop("hores")
    )


# Redundància i selecció


def redundancia(subconjunt: pl.DataFrame, finestres) -> pl.DataFrame:
    """Spearman entre finestres: mitjana, mínim i màxim sobre les variables homòlogues."""
    noms = [n for n, _, _, _ in variables_de_finestra(finestres)]
    rangs = subconjunt.select([pl.col(n).cast(pl.Float64).rank("average").alias(n) for n in noms])
    files = []
    for a, b in itertools.combinations(finestres, 2):
        valors = []
        for rol in ROLS:
            for e in ESTADISTICS:
                v = rangs.select(pl.corr(f"g2_{rol}_{e}_{a}", f"g2_{rol}_{e}_{b}")).item()
                if v is not None and not np.isnan(v):
                    valors.append(float(v))
        files.append(
            {
                "a": a,
                "b": b,
                "rho_mitjana": float(np.mean(valors)) if valors else 0.0,
                "rho_minima": float(np.min(valors)) if valors else 0.0,
                "rho_maxima": float(np.max(valors)) if valors else 0.0,
                "n": len(valors),
            }
        )
    return pl.DataFrame(files)


def taula_rho(parelles: pl.DataFrame) -> dict[frozenset, float]:
    return {frozenset((r["a"], r["b"])): r["rho_mitjana"] for r in parelles.iter_rows(named=True)}


def seleccio_greedy(
    ordre, rho, tau, maxim=MAXIM_FINESTRES, minim=MINIM_FINESTRES, rellevancies=None
) -> tuple[list[str], bool]:
    """Finestres triades i si s'ha fet servir l'alternativa. Una finestra amb R <= 0 no s'afegeix
    al pas greedy."""
    triades: list[str] = []
    for f in ordre:
        if len(triades) >= maxim:
            break
        if rellevancies is not None and rellevancies[f] <= 0:
            continue
        if all(abs(rho[frozenset((f, c))]) <= tau for c in triades):
            triades.append(f)
    alternativa = False
    if len(triades) < minim:
        alternativa = True
        resta = [f for f in ordre if f not in triades]
        resta.sort(
            key=lambda f: (
                max([abs(rho[frozenset((f, c))]) for c in triades] or [0.0]),
                ordre.index(f),
            )
        )
        triades += resta[: minim - len(triades)]
    return triades, alternativa


# Experiment


def executa_experiment(
    taula: pl.DataFrame, lim: dict, finestres=CANDIDATES, tau=TAU, taus=TAU_SENSIBILITAT
) -> dict[str, Any]:
    admissio = admissibilitat(taula, lim, finestres)
    admeses = [r for r in admissio if r["admissible"]]
    if len(admeses) < MINIM_FINESTRES:
        raise SystemExit(
            f"Només hi ha {len(admeses)} finestres admissibles; en calen {MINIM_FINESTRES}."
        )
    admissibles = [r["finestra"] for r in admeses]
    comu_des_de = max(r["comparable_des_de"] for r in admeses)
    totes = calcula_variables(taula, lim, admissibles)
    subconjunt = totes.filter(pl.col("timestamp") >= comu_des_de)
    entrenament = subconjunt.filter(pl.col("timestamp") < lim["final_entrenament"])
    validacio = subconjunt.filter(pl.col("timestamp") >= lim["final_entrenament"])
    if (
        entrenament.height == 0
        or validacio.height == 0
        or entrenament["y"].sum() == 0
        or validacio["y"].sum() == 0
    ):
        raise SystemExit("El subconjunt comú no té positius a l'entrenament i a la validació.")
    meitat = lim["final_entrenament"] + (lim["final_validacio"] - lim["final_entrenament"]) / 2
    variables = variables_de_finestra(admissibles) + variables_sense_finestra()
    taula_variables = avalua_variables(entrenament, validacio, variables, meitat)
    rell = rellevancia(taula_variables)
    parelles = redundancia(subconjunt, admissibles)
    rho = taula_rho(parelles)
    ordre = rell["finestra"].to_list()
    valors_r = dict(zip(rell["finestra"].to_list(), rell["R"].to_list(), strict=True))
    seleccio = {}
    for t in sorted({tau, *taus}):
        triades, alternativa = seleccio_greedy(ordre, rho, t, rellevancies=valors_r)
        seleccio[t] = {"finestres": triades, "alternativa": alternativa}
    return {
        "admissibilitat": admissio,
        "admissibles": admissibles,
        "comu_des_de": comu_des_de,
        "variables": taula_variables,
        "rellevancia": rell,
        "parelles": parelles,
        "seleccio": seleccio,
        "tau": tau,
        "dades": {
            "files_seleccio": totes.height,
            "files_comunes": subconjunt.height,
            "files_entrenament": entrenament.height,
            "files_validacio": validacio.height,
            "positius_entrenament": int(entrenament["y"].sum()),
            "positius_validacio": int(validacio["y"].sum()),
        },
    }


def finestra_mes_llarga(finestres) -> str:
    return max(finestres, key=lambda f: HORES_FINESTRA[f])


def construeix_especificacio(res: dict, lim: dict, cobertura: pl.DataFrame) -> dict[str, Any]:
    triada = res["seleccio"][res["tau"]]
    mes_llarga = finestra_mes_llarga(triada["finestres"])
    return {
        "versio": 1,
        "estat": "finestres_triades",
        "causalitat": {"interval": "[t - W, t)", "tancat": "esquerra", "mateix_minut": "exclos"},
        "grup1": list(GRUP1),
        "grup2": {
            "finestres_candidates": list(CANDIDATES),
            "finestres_admissibles": res["admissibles"],
            "finestres": triada["finestres"],
            "estadistics": list(ESTADISTICS),
            "sense_finestra": list(SENSE_FINESTRA),
            "hores_historia": HORES_FINESTRA[mes_llarga],
        },
        "seleccio": {
            "decisio": DECISIO,
            "tau": res["tau"],
            "alternativa": triada["alternativa"],
            "subconjunt_comu_des_de": res["comu_des_de"].strftime("%Y-%m-%d %H:%M"),
            "dades_fins_a": lim["final_validacio"].strftime("%Y-%m-%d %H:%M"),
            "dades": res["dades"],
            "rellevancia": {
                r["finestra"]: round(r["R"], 5) for r in res["rellevancia"].iter_rows(named=True)
            },
            "sensibilitat": {
                str(t): v["finestres"] for t, v in res["seleccio"].items() if t != res["tau"]
            },
            "cobertura_entrenament_finestra_mes_llarga": {
                r["plec"]: round(r[mes_llarga], 3) for r in cobertura.iter_rows(named=True)
            },
        },
    }


# Sortides


def informa(res: dict, cobertura: pl.DataFrame) -> None:
    registre.info("Admissibilitat (cada finestra es jutja només on està completament observada):")
    for r in res["admissibilitat"]:
        registre.info(
            f"  {r['finestra']}: des de {r['comparable_des_de']:%Y-%m-%d %H:%M}; entrenament "
            f"{r['files_entrenament']} files i {r['positius_entrenament']} positius; validació "
            f"{r['files_validacio']} files i {r['positius_validacio']} positius; "
            f"{100 * r['fraccio_files']:.1f} % de les files; "
            f"{'admissible' if r['admissible'] else 'NO admissible'}"
        )
    registre.info("Cobertura temporal de l'entrenament de cada plec (només dates del protocol):")
    for r in cobertura.iter_rows(named=True):
        valors = ", ".join(f"{f} {100 * r[f]:.0f} %" for f in CANDIDATES)
        registre.info(f"  {r['plec']}: {valors}")
    d = res["dades"]
    registre.info(
        f"Subconjunt comú des de {res['comu_des_de']:%Y-%m-%d %H:%M}: {d['files_comunes']} files "
        f"(entrenament {d['files_entrenament']} amb {d['positius_entrenament']} positius; "
        f"validació {d['files_validacio']} amb {d['positius_validacio']} positius)"
    )
    registre.info("Rellevància per finestra (R = mitjana de l'AUC de validació amb signe - 0.5):")
    for r in res["rellevancia"].iter_rows(named=True):
        registre.info(
            f"  {r['finestra']}: R {r['R']:.4f} (meitats {r['R_m1']:.4f} i {r['R_m2']:.4f}); "
            f"AUC entrenament - validació {r['bretxa']:.4f}; lift mitjà {r['lift_mitja']:.2f}; "
            f"{r['inversions']} de {r['n_variables']} variables per sota de 0.5"
        )
    registre.info("Redundància entre finestres (Spearman sobre variables homòlogues):")
    for r in res["parelles"].iter_rows(named=True):
        registre.info(
            f"  {r['a']} i {r['b']}: mitjana {r['rho_mitjana']:.3f}, mínima {r['rho_minima']:.3f}, "
            f"màxima {r['rho_maxima']:.3f}"
        )
    registre.info("Selecció greedy:")
    for t, v in res["seleccio"].items():
        marca = "decisió" if t == res["tau"] else "sensibilitat"
        alternativa = " (amb alternativa)" if v["alternativa"] else ""
        registre.info(f"  tau {t}: {v['finestres']}{alternativa} ({marca})")


def desa_informes(res: dict, cobertura: pl.DataFrame) -> None:
    RUTA_VARIABLES.mkdir(parents=True, exist_ok=True)
    res["variables"].write_csv(RUTA_VARIABLES / "finestres_variables.csv")
    res["rellevancia"].write_csv(RUTA_VARIABLES / "finestres_rellevancia.csv")
    res["parelles"].write_csv(RUTA_VARIABLES / "finestres_parelles.csv")
    cobertura.write_csv(RUTA_VARIABLES / "finestres_cobertura_plecs.csv")
    pl.DataFrame(
        [
            {**r, "comparable_des_de": r["comparable_des_de"].strftime("%Y-%m-%d %H:%M")}
            for r in res["admissibilitat"]
        ]
    ).write_csv(RUTA_VARIABLES / "finestres_admissibilitat.csv")
    from tfm_aml.variables.figures import figura_finestres

    figura_finestres(res)


def carrega_dades() -> pl.DataFrame:
    """Taula de transaccions amb les columnes del grup 2 i l'etiqueta, ordenada per id."""
    from tfm_aml.eda.comu import carrega_taula

    taula = carrega_taula().select(*COLUMNES_GRUP2, pl.col("is_laundering").alias("y"))
    return taula.sort("id_transaccio")


def comprova_origen(taula: pl.DataFrame, origen: datetime) -> None:
    if abs((taula["timestamp"].min() - origen).total_seconds()) > 60:
        raise SystemExit(
            f"L'origen de les dades ({taula['timestamp'].min()}) no coincideix amb el del "
            f"protocol ({origen})."
        )


def finestres(arguments: list[str]) -> int:
    """Tasca «bloc4 finestres»: experiment de finestres i especificació de variables."""
    lector = argparse.ArgumentParser(prog="bloc4 finestres")
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    assegura_registrada(DECISIO)
    protocol = protocol_congelat()
    lim = limits(protocol)
    taula = carrega_dades()
    comprova_origen(taula, lim["origen"])
    res = executa_experiment(taula, lim)
    cobertura = cobertura_plecs(protocol)
    informa(res, cobertura)
    desa_informes(res, cobertura)
    ruta = especificacio.escriu(construeix_especificacio(res, lim, cobertura), forca=opcions.forca)
    registre.info(f"Finestres triades: {res['seleccio'][res['tau']]['finestres']}")
    registre.info(f"Escrit: {RUTA_VARIABLES} i {ruta}")
    return 0
