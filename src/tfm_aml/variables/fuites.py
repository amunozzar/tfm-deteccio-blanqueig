"""Bloc 4a: proves de fuita i d'estabilitat de la matriu final de variables (Kaufman et al., 2012).

Els llindars són constants d'aquest fitxer i formen part del commit anterior a l'execució. Hi ha
dos nivells: FALLA atura la tasca i impedeix tancar el bloc; REVISAR és una alerta que es llegeix
i es justifica a la memòria.

  1. Estàtica (etiqueta i patró): cap columna ni cap fitxer font de les variables fa servir
     l'etiqueta, l'identificador d'intent, la tipologia o el dia de la setmana.
  2. Truncament conjunt (grups 1, 2 i 3): es calcula la matriu amb tot el tram i amb el tram
     tallat; les files del passat han de ser idèntiques, i la matriu desada ha de coincidir amb el
     recàlcul. FALLA si hi ha cap diferència.
  3. Importància univariant sospitosa: AUC i lift d'AP de cada variable a la validació (signe
     fixat a l'entrenament). REVISAR a partir d'AUC_REVISAR o LIFT_REVISAR; FALLA a partir
     d'AUC_FALLA o LIFT_FALLA.
  4. Etiqueta barrejada i sostre: el model amb les etiquetes d'entrenament permutades s'avalua a la
     validació amb les etiquetes reals i el seu lift d'AP ha de ser a prop d'1 (FALLA a partir de
     LIFT_NUL_MAXIM). També es compara el lift del model amb totes les variables amb el del model
     amb les variables mínimes (REVISAR si el quocient supera QUOCIENT_SOSTRE).
  5. Estabilitat (PSI) de cada variable entre l'entrenament i la validació de F1, amb talls per
     decils de l'entrenament i una classe per als NaN. VIGILAR a partir de PSI_VIGILAR i REVISAR a
     partir de PSI_REVISAR (Siddiqi, 2006; Yurdakul, 2018). No FALLA mai: la deriva no és una
     fuita, i excloure una variable requereix una entrada nova al registre.

Només es llegeixen files i etiquetes anteriors al final de la validació del plec F1 (cap dada de
prova). Els models s'entrenen a la GPU per defecte (D0); amb --dispositiu cpu es reprodueixen
exactament els models del projecte antic (diagnòstic R3).
"""

import argparse
import inspect
import json
import math
import re
import time
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from tfm_aml import missatges
from tfm_aml.avaluacio.protocol import protocol_congelat
from tfm_aml.variables import comportament, especificacio, families, graf, matriu, transaccionals
from tfm_aml.variables.finestres import RUTA_VARIABLES, avalua_variables, limits
from tfm_aml.variables.minimes import RUTA_VARIABLES_MINIMES, VARIABLES

registre = missatges.obte(__name__)

AUC_REVISAR, AUC_FALLA = 0.80, 0.95
LIFT_REVISAR, LIFT_FALLA = 10.0, 50.0
LIFT_NUL_MAXIM = 2.0
QUOCIENT_SOSTRE = 3.0
PSI_VIGILAR, PSI_REVISAR = 0.10, 0.25
PSI_CLASSES, PSI_EPSILON = 10, 1e-4
# Patrons prohibits al codi font de les variables (es construeixen sense escriure'ls literalment,
# perquè aquest fitxer no s'hi pugui confondre).
PATRONS = (
    "id_" + "intent",
    "tipo" + "logia",
    "is_" + "laundering",
    "[\"']" + "y" + "[\"']",
    r"\bdia_" + r"setmana\b",
)
COLUMNES_PROHIBIDES = ("y", "is_laundering", "id_intent", "tipologia", "dia_setmana")
MODULS_VARIABLES = (transaccionals, comportament, graf, families, matriu)
RUTA_FUITES = RUTA_VARIABLES / "fuites.json"


# 1. Estàtica


def patrons_al_codi(codi: str) -> list[str]:
    return [patro for patro in PATRONS if re.search(patro, codi)]


def comprovacio_estatica(columnes, moduls=MODULS_VARIABLES) -> list[str]:
    problemes = []
    for c in columnes:
        if c.lower() in COLUMNES_PROHIBIDES or c.lower().startswith("dia_setmana"):
            problemes.append(f"columna prohibida: {c}")
    for modul in moduls:
        for patro in patrons_al_codi(inspect.getsource(modul)):
            problemes.append(f"{modul.__name__} conté {patro}")
    return problemes


# 2. Truncament conjunt


def columnes_diferents(a: pl.DataFrame, b: pl.DataFrame) -> list[str]:
    return [
        c for c in a.columns if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)
    ]


def truncament_conjunt(
    taula: pl.DataFrame, finestres, hores_tram, hores_tall, construeix=None, desada=None
) -> dict:
    """Compara construeix(tram complet) amb construeix(tram tallat) a les files del tram tallat,
    per a totes les variables. Si es dona la matriu desada, també compara el tram complet amb les
    seves files."""
    funcio = matriu.construeix if construeix is None else construeix
    t0 = taula["timestamp"].min()
    complet = taula.filter(pl.col("timestamp") < t0 + timedelta(hours=hores_tram))
    tallat = complet.filter(pl.col("timestamp") <= t0 + timedelta(hours=hores_tall))
    inici = time.perf_counter()
    a = funcio(complet, finestres)
    b = funcio(tallat, finestres)
    a_tallat = a.join(tallat.select("id_transaccio"), on="id_transaccio", how="inner").sort(
        "id_transaccio"
    )
    dolentes = columnes_diferents(a_tallat, b.sort("id_transaccio"))
    resultat = {
        "files_completes": complet.height,
        "files_tallades": tallat.height,
        "segons": time.perf_counter() - inici,
        "diferents": dolentes,
        "comparades": a.width - 1,
        "diferents_desada": None,
    }
    if desada is not None:
        s = (
            a.select("id_transaccio")
            .join(desada, on="id_transaccio", how="left")
            .sort("id_transaccio")
        )
        resultat["diferents_desada"] = (
            columnes_diferents(a.sort("id_transaccio").select(s.columns), s)
            if s.height == a.height
            else ["files"]
        )
    return resultat


def per_grup(columnes) -> dict[str, list[str]]:
    resultat: dict[str, list[str]] = {}
    for c in columnes:
        resultat.setdefault(families.FAMILIES[families.familia(c)][0], []).append(c)
    return resultat


# 3. Univariant


def error_nul(positius: int, negatius: int) -> float:
    """Error estàndard de l'AUC sota la hipòtesi nul·la (Mann i Whitney; Hanley i McNeil, 1982)."""
    return math.sqrt((positius + negatius + 1) / (12.0 * positius * negatius))


def classifica(taula: pl.DataFrame, positius: int, negatius: int):
    """(taula amb z, FALLA, REVISAR). Les variables que fallen no surten a REVISAR."""
    error = error_nul(positius, negatius)
    auc = pl.col("auc_validacio").fill_nan(0.0)
    t = taula.with_columns(((auc - 0.5) / error).alias("z"))
    falla = t.filter(pl.any_horizontal(auc >= AUC_FALLA, pl.col("lift_validacio") >= LIFT_FALLA))
    revisa = t.filter(
        pl.any_horizontal(auc >= AUC_REVISAR, pl.col("lift_validacio") >= LIFT_REVISAR)
    )
    revisa = revisa.filter(~pl.col("variable").is_in(falla["variable"].to_list()))
    return t, falla, revisa


def cribratge(entrenament: pl.DataFrame, validacio: pl.DataFrame, columnes, meitat):
    variables = [(c, "cap", "cap", "cap") for c in columnes]
    taula = avalua_variables(entrenament, validacio, variables, meitat).drop(
        "finestra", "rol", "estadistic"
    )
    positius = int(validacio["y"].sum())
    t, falla, revisa = classifica(taula, positius, validacio.height - positius)
    constants = [c for c in columnes if entrenament[c].n_unique() <= 1]
    return t, falla, revisa, constants


# 4. Etiqueta barrejada i sostre


def lift_model(x_ajust, y_ajust, x_aval, y_aval, llavor, arbres, dispositiu) -> float:
    from tfm_aml.avaluacio.ablacio import nou_model, puntua

    model = nou_model(y_ajust, llavor, arbres, dispositiu)
    model.fit(x_ajust, y_ajust, verbose=False)
    s = puntua(model, x_aval)
    return float(average_precision_score(y_aval, s) / y_aval.mean())


def comprovacions_models(
    entrenament, validacio, columnes, llavors, arbres, dispositiu, minimes=None
) -> dict:
    """Lift d'AP a la validació: model real, models amb etiquetes d'entrenament permutades i
    model amb les variables mínimes."""
    y_e, y_v = entrenament["y"].to_numpy(), validacio["y"].to_numpy()
    x_e, x_v = entrenament.select(columnes).to_numpy(), validacio.select(columnes).to_numpy()
    resultat = {
        "real": lift_model(x_e, y_e, x_v, y_v, 0, arbres, dispositiu),
        "nul": [],
        "minimes": None,
    }
    for llavor in range(llavors):
        permutades = np.random.default_rng(1000 + llavor).permutation(y_e)
        resultat["nul"].append(lift_model(x_e, permutades, x_v, y_v, llavor, arbres, dispositiu))
    if minimes is not None:

        def tria(d: pl.DataFrame) -> np.ndarray:
            return (
                d.select("id_transaccio")
                .join(minimes, on="id_transaccio", how="left", maintain_order="left")
                .select(VARIABLES)
                .to_numpy()
            )

        resultat["minimes"] = lift_model(
            tria(entrenament), y_e, tria(validacio), y_v, 0, arbres, dispositiu
        )
        resultat["quocient"] = (
            resultat["real"] / resultat["minimes"] if resultat["minimes"] > 0 else float("nan")
        )
    return resultat


# 5. Estabilitat (PSI)


def psi(referencia, nova, classes: int = PSI_CLASSES, epsilon: float = PSI_EPSILON) -> float:
    """Índex d'estabilitat de la població de «nova» respecte de «referencia»: suma de
    (q - p) · ln(q / p) sobre les classes. Els talls són els quantils de la referència (sense NaN)
    i els NaN formen una classe pròpia; les classes buides es substitueixen per epsilon. És
    invariant a les transformacions monòtones creixents de la variable."""
    referencia = np.asarray(referencia, dtype=np.float64)
    nova = np.asarray(nova, dtype=np.float64)
    valids = ~np.isnan(referencia)
    talls = (
        np.unique(np.quantile(referencia[valids], np.linspace(0.0, 1.0, classes + 1)[1:-1]))
        if valids.any()
        else np.zeros(0)
    )

    def quota(x):
        index = np.where(np.isnan(x), len(talls) + 1, np.searchsorted(talls, x, side="left"))
        return np.bincount(index, minlength=len(talls) + 2) / max(len(x), 1)

    p = np.clip(quota(referencia), epsilon, None)
    q = np.clip(quota(nova), epsilon, None)
    return float(np.sum((q - p) * np.log(q / p)))


def nivell_psi(valor: float) -> str:
    if valor >= PSI_REVISAR:
        return "revisar"
    return "vigilar" if valor >= PSI_VIGILAR else "estable"


def taula_psi(entrenament: pl.DataFrame, validacio: pl.DataFrame, columnes) -> pl.DataFrame:
    files = []
    for c in columnes:
        a, b = entrenament[c].to_numpy(), validacio[c].to_numpy()
        valor = psi(a, b)
        files.append(
            {
                "variable": c,
                "familia": families.familia(c),
                "psi": valor,
                "nivell": nivell_psi(valor),
                "nan_entrenament": float(np.isnan(a).mean()),
                "nan_validacio": float(np.isnan(b).mean()),
            }
        )
    esquema = {
        "variable": pl.String,
        "familia": pl.String,
        "psi": pl.Float64,
        "nivell": pl.String,
        "nan_entrenament": pl.Float64,
        "nan_validacio": pl.Float64,
    }
    return pl.DataFrame(files, schema=esquema).sort("psi", descending=True)


# Tasca


def carrega_f1(lim: dict):
    from tfm_aml.eda.comu import carrega_taula

    if not matriu.RUTA_MATRIU.exists():
        raise SystemExit("Falta la matriu de variables: executa primer «bloc4 matriu».")
    etiquetes = (
        carrega_taula()
        .select("id_transaccio", "timestamp", pl.col("is_laundering").alias("y"))
        .filter(pl.col("timestamp") < lim["final_validacio"])
    )
    dades = etiquetes.join(
        pl.read_parquet(matriu.RUTA_MATRIU), on="id_transaccio", how="inner"
    ).sort(["timestamp", "id_transaccio"])
    if dades.height != etiquetes.height:
        raise SystemExit("La matriu desada no cobreix totes les transaccions: torna a executar-la.")
    t = pl.col("timestamp")
    entrenament = dades.filter((t >= lim["inici_entrenament"]) & (t < lim["final_entrenament"]))
    validacio = dades.filter((t >= lim["final_entrenament"]) & (t < lim["final_validacio"]))
    meitat = lim["final_entrenament"] + (lim["final_validacio"] - lim["final_entrenament"]) / 2
    return entrenament, validacio, meitat


def llindars() -> dict:
    return {
        "auc_revisar": AUC_REVISAR,
        "auc_falla": AUC_FALLA,
        "lift_revisar": LIFT_REVISAR,
        "lift_falla": LIFT_FALLA,
        "lift_nul_maxim": LIFT_NUL_MAXIM,
        "quocient_sostre": QUOCIENT_SOSTRE,
        "psi_vigilar": PSI_VIGILAR,
        "psi_revisar": PSI_REVISAR,
    }


def llista(valors) -> str:
    return ", ".join(valors) if valors else "cap"


def fuites(arguments: list[str]) -> int:
    """Tasca «bloc4 fuites»."""
    lector = argparse.ArgumentParser(prog="bloc4 fuites")
    lector.add_argument("--hores-tram", type=float, default=96.0)
    lector.add_argument("--hores-tall", type=float, default=72.0)
    lector.add_argument("--llavors", type=int, default=2)
    lector.add_argument("--arbres", type=int, default=100)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--sense-models", action="store_true")
    opcions = lector.parse_args(arguments)
    lim = limits(protocol_congelat())
    finestres = especificacio.finestres()
    columnes = matriu.columnes_variables(finestres)
    falles: list[str] = []
    revisions: list[str] = []
    informe: dict = {
        "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "variables": len(columnes),
        "llindars": llindars(),
        "dispositiu": opcions.dispositiu,
    }

    registre.info("1. Estàtica (etiqueta i patró)")
    problemes = comprovacio_estatica(columnes)
    informe["estatica"] = problemes
    registre.info(
        "   correcta: cap columna ni cap font prohibides"
        if not problemes
        else "   FALLA: " + "; ".join(problemes)
    )
    falles += [f"estàtica: {p}" for p in problemes]

    registre.info("2. Truncament conjunt")
    desada = pl.read_parquet(matriu.RUTA_MATRIU) if matriu.RUTA_MATRIU.exists() else None
    if desada is None:
        registre.info("   (no hi ha matriu desada: només es compara el tram complet amb el tallat)")
    taula = matriu.carrega_entrada()
    tr = truncament_conjunt(taula, finestres, opcions.hores_tram, opcions.hores_tall, desada=desada)
    registre.info(
        f"   files: tram complet {tr['files_completes']}, tram tallat {tr['files_tallades']} "
        f"(fins a l'origen + {opcions.hores_tall:g} h); {tr['comparades']} variables; "
        f"{tr['segons']:.0f} s"
    )
    for grup, cols in per_grup(columnes).items():
        n = len([c for c in tr["diferents"] if c in cols])
        registre.info(
            f"   {grup}: {len(cols)} variables, {n} amb diferències: "
            f"{'correcte' if n == 0 else 'FALLA'}"
        )
    if tr["diferents_desada"] is not None:
        registre.info(
            "   matriu desada i recàlcul del tram complet: "
            + ("idèntics" if not tr["diferents_desada"] else f"FALLA a {tr['diferents_desada']}")
        )
    informe["truncament"] = {
        k: tr[k] for k in ("files_completes", "files_tallades", "diferents", "diferents_desada")
    }
    falles += [f"truncament: {c}" for c in tr["diferents"]]
    falles += [f"matriu desada: {c}" for c in (tr["diferents_desada"] or [])]
    del taula, desada

    registre.info("3. Importància univariant (només entrenament i validació de F1)")
    entrenament, validacio, meitat = carrega_f1(lim)
    taula_u, falla, revisa, constants = cribratge(entrenament, validacio, columnes, meitat)
    RUTA_VARIABLES.mkdir(parents=True, exist_ok=True)
    ordenada = taula_u.sort("auc_validacio", descending=True)
    ordenada.write_csv(RUTA_VARIABLES / "cribratge_univariant.csv")
    for r in ordenada.head(8).iter_rows(named=True):
        registre.info(
            f"   {r['variable']}: AUC {r['auc_validacio']:.4f}, lift {r['lift_validacio']:.2f}, "
            f"z {r['z']:.1f}, fracció no nul·la {r['no_zero_validacio']:.3f}"
        )
    registre.info(
        f"   llindars: REVISAR a AUC >= {AUC_REVISAR} o lift >= {LIFT_REVISAR}; "
        f"FALLA a AUC >= {AUC_FALLA} o lift >= {LIFT_FALLA}"
    )
    registre.info(
        f"   FALLA: {llista(falla['variable'].to_list())}; "
        f"REVISAR: {llista(revisa['variable'].to_list())}; "
        f"constants a l'entrenament: {llista(constants)}"
    )
    informe["univariant"] = {
        "falla": falla["variable"].to_list(),
        "revisar": revisa["variable"].to_list(),
        "constants": constants,
        "auc_maxima": float(np.nanmax(taula_u["auc_validacio"].to_numpy())),
        "lift_maxim": float(np.nanmax(taula_u["lift_validacio"].to_numpy())),
    }
    falles += [f"univariant: {c}" for c in falla["variable"].to_list()]
    revisions += [f"univariant: {c}" for c in revisa["variable"].to_list()]
    revisions += [f"constant: {c}" for c in constants]

    if opcions.sense_models:
        registre.info("4. Etiqueta barrejada: omesa (--sense-models)")
    else:
        registre.info(
            f"4. Etiqueta barrejada i sostre del model (validació de F1, {opcions.dispositiu})"
        )
        minimes = (
            pl.read_parquet(RUTA_VARIABLES_MINIMES) if RUTA_VARIABLES_MINIMES.exists() else None
        )
        models = comprovacions_models(
            entrenament,
            validacio,
            columnes,
            opcions.llavors,
            opcions.arbres,
            opcions.dispositiu,
            minimes,
        )
        registre.info(f"   lift d'AP del model amb totes les variables: {models['real']:.2f}")
        registre.info(
            f"   lift d'AP amb les etiquetes d'entrenament permutades: "
            f"{', '.join(f'{x:.2f}' for x in models['nul'])} (FALLA a partir de {LIFT_NUL_MAXIM})"
        )
        if models["minimes"] is not None:
            registre.info(
                f"   lift d'AP amb les variables mínimes: {models['minimes']:.2f}; quocient "
                f"{models['quocient']:.2f} (REVISAR a partir de {QUOCIENT_SOSTRE})"
            )
            if models["quocient"] > QUOCIENT_SOSTRE:
                revisions.append(
                    f"sostre: el lift multiplica per {models['quocient']:.1f} el de les "
                    "variables mínimes"
                )
        informe["models"] = models
        falles += [
            f"etiqueta barrejada: lift {x:.2f}" for x in models["nul"] if x >= LIFT_NUL_MAXIM
        ]

    registre.info("5. Estabilitat (PSI entre l'entrenament i la validació de F1)")
    taula_p = taula_psi(entrenament, validacio, columnes)
    taula_p.write_csv(RUTA_VARIABLES / "psi.csv")
    for r in taula_p.head(8).iter_rows(named=True):
        registre.info(
            f"   {r['variable']}: PSI {r['psi']:.3f} ({r['nivell']}); NaN a l'entrenament "
            f"{r['nan_entrenament']:.3f} i a la validació {r['nan_validacio']:.3f}"
        )
    psi_revisa = taula_p.filter(pl.col("nivell") == "revisar")["variable"].to_list()
    psi_vigila = taula_p.filter(pl.col("nivell") == "vigilar")["variable"].to_list()
    registre.info(
        f"   llindars: vigilar a PSI >= {PSI_VIGILAR}; REVISAR a PSI >= {PSI_REVISAR} "
        "(cap FALLA: la deriva no és una fuita)"
    )
    registre.info(
        f"   REVISAR ({len(psi_revisa)}): {llista(psi_revisa)}; vigilar: {len(psi_vigila)}; "
        f"estables: {taula_p.height - len(psi_revisa) - len(psi_vigila)}"
    )
    informe["psi"] = {
        "revisar": psi_revisa,
        "vigilar": psi_vigila,
        "maxim": float(taula_p["psi"].max()),
    }
    if psi_revisa:
        mostrades = ", ".join(psi_revisa[:6])
        if len(psi_revisa) > 6:
            mostrades += f" i {len(psi_revisa) - 6} més"
        revisions.append(f"psi: {len(psi_revisa)} variables amb PSI >= {PSI_REVISAR} ({mostrades})")

    informe["falles"], informe["revisions"] = falles, revisions
    RUTA_FUITES.write_text(
        json.dumps(informe, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    registre.info("Resum")
    if falles:
        registre.info("  FALLA: " + "; ".join(falles))
        registre.info("PROVES DE FUITA: FALLA (el bloc no es pot tancar)")
        return 1
    registre.info("  REVISAR: " + ("; ".join(revisions) if revisions else "cap"))
    if not opcions.sense_models:
        especificacio.afegeix_seccions(
            {
                "estat": "fuites_comprovades",
                "fuites": {
                    "data": informe["data"],
                    "truncament_grups": {g: "correcte" for g in per_grup(columnes)},
                    "falles": 0,
                    "revisions": revisions,
                    "psi_revisar": psi_revisa,
                    "llindars": llindars(),
                },
            }
        )
    registre.info("PROVES DE FUITA: superades (truncament correcte als tres grups)")
    return 0
