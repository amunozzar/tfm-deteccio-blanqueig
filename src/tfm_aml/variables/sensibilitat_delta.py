"""Bloc 4b: sensibilitat al delta dels microlots (D9): precisió, latència, rendiment i vista de lot.

Per a cada delta (60, 300, 900 i 3600 s) es reconstrueixen les variables dels grups 2 i 3 amb la
mateixa definició de lot que el servei (microlots.construeix_per_lots) i es torna a entrenar el
model amb aquesta matriu. Tot es mesura només al plec F1:

  - Només es carreguen les files anteriors al final de la validació de F1. Cap fila de prova de cap
    plec entra al codi (la validació de F2 i F3 és el període de prova de F1 i F2).
  - El model és XGBoost amb els paràmetres de la línia de base, 300 arbres fixos i sense parada
    anticipada: triar els arbres amb la validació faria dependre el model del delta. Es repeteix
    amb deu llavors. S'entrena a la GPU per defecte (D0).
  - La regla es va registrar abans d'executar (D9): el delta d'operació és el més gran tal que ell
    i tots els més petits tenen el recall a 240 alertes per dia i el lift mitjans (entre llavors)
    com a mínim el 90 % dels del delta de referència (60 s). La tolerància és una decisió de
    disseny que no deriva de cap font.

Mesures per delta: AP, lift, recall i precisió a 240 i 1000 alertes per dia, recall per
tipologia, latència de detecció (espera des de la marca de temps fins al tancament del lot dels
positius detectats al llindar k240 de la validació: mitjana i p95), rendiment del bucle de servei
(transaccions per segon i p95 per lot) i vista de lot (puntuació del lot = màxim de les
puntuacions).
"""

import argparse
import json
import time
from datetime import timedelta

import numpy as np
import polars as pl
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from tfm_aml import missatges
from tfm_aml.avaluacio.metriques import Puntuacions, ajusta_llindars
from tfm_aml.avaluacio.protocol import protocol_congelat
from tfm_aml.configuracio import RUTA_CONFIGS
from tfm_aml.registre import assegura_registrada
from tfm_aml.variables import especificacio, matriu
from tfm_aml.variables import microlots as ml
from tfm_aml.variables.finestres import limits
from tfm_aml.variables.flux import RUTA_MICROLOTS

registre = missatges.obte(__name__)

DECISIO = "D9"
TOLERANCIA = 0.10
CLAUS_DECISIO = ("recall240", "lift")
PRESSUPOSTOS = (240, 1000)
ARBRES = 300
LLAVORS = 10
HORES_BANC = 24.0
RUTA_CONFIG = RUTA_CONFIGS / "microlots.yaml"


# Mesures


def espera_deteccio(segons, delta) -> np.ndarray:
    """Segons entre la marca de temps i el tancament del seu lot (cota superior de la latència de
    detecció: la marca de temps té resolució de minut)."""
    segons = np.asarray(segons, dtype=np.int64)
    return (segons // delta) * delta + delta - segons


def latencia_detectats(segons, s, y, llindar, delta) -> dict:
    """Espera (mitjana i p95) dels positius que puntuen per sobre del llindar o hi són iguals."""
    y = np.asarray(y)
    detectats = (y == 1) & (np.asarray(s, dtype=np.float64) >= llindar)
    n = int(detectats.sum())
    if n == 0:
        return {"detectats": 0, "espera_mitjana_s": float("nan"), "espera_p95_s": float("nan")}
    espera = espera_deteccio(np.asarray(segons)[detectats], delta)
    return {
        "detectats": n,
        "espera_mitjana_s": float(espera.mean()),
        "espera_p95_s": float(np.percentile(espera, 95)),
    }


def vista_lot(segons, s, y, delta) -> dict:
    """Puntuació del lot = màxim de les puntuacions; etiqueta del lot = hi ha algun positiu.
    «localitza»: entre els lots positius, fracció on la transacció de puntuació màxima és realment
    un positiu."""
    segons = np.asarray(segons, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y)
    lot = segons // delta
    ordre = np.lexsort((-s, lot))
    lot_ordenat = lot[ordre]
    inicis = np.r_[0, np.flatnonzero(np.diff(lot_ordenat)) + 1]
    primera = ordre[inicis]
    maxim = s[primera]
    positiu = np.add.reduceat((y[ordre] == 1).astype(np.int64), inicis) > 0
    n_lots = len(inicis)
    dues_classes = 0 < int(positiu.sum()) < n_lots
    return {
        "n": n_lots,
        "prevalenca": float(positiu.mean()),
        "auc": float(roc_auc_score(positiu, maxim)) if dues_classes else float("nan"),
        "ap": float(average_precision_score(positiu, maxim)) if positiu.any() else float("nan"),
        "localitza": float(np.mean(y[primera][positiu] == 1)) if positiu.any() else float("nan"),
    }


def resumeix(per_llavor: list[dict]) -> dict:
    """{clau: {"mitjana", "desviacio"}} sobre les llavors per a totes les claus numèriques."""
    resultat = {}
    for k in per_llavor[0]:
        v = np.array([r[k] for r in per_llavor], dtype=float)
        if not np.isfinite(v).any():
            resultat[k] = {"mitjana": float("nan"), "desviacio": float("nan")}
        else:
            resultat[k] = {
                "mitjana": float(np.nanmean(v)),
                "desviacio": float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else 0.0,
            }
    return resultat


def decideix(
    resum: dict, tolerancia=TOLERANCIA, referencia=ml.DELTA_REFERENCIA, claus=CLAUS_DECISIO
) -> dict:
    """resum: {delta: {clau: {"mitjana", "desviacio"}}}. Delta d'operació: el més gran tal que ell
    i tots els més petits mantenen cada clau dins de la tolerància respecte de la referència."""
    base = {k: resum[referencia][k]["mitjana"] for k in claus}

    def relatiu(valor, k):
        return valor / base[k] if np.isfinite(base[k]) and base[k] > 0 else float("nan")

    relatius, admissibles = {}, {}
    for d in sorted(resum):
        relatius[d] = {k: relatiu(resum[d][k]["mitjana"], k) for k in claus}
        admissibles[d] = all(
            np.isfinite(relatius[d][k]) and relatius[d][k] >= 1.0 - tolerancia - 1e-12
            for k in claus
        )
    operacio = referencia
    for d in sorted(resum):
        if d <= referencia:
            continue
        if not admissibles[d]:
            break
        operacio = d
    soroll = {k: relatiu(resum[referencia][k]["desviacio"], k) for k in claus}
    return {
        "operacio": int(operacio),
        "admissibles": {int(d): bool(v) for d, v in admissibles.items()},
        "relatius": relatius,
        "soroll_referencia": soroll,
        "avis_soroll": bool(any(np.isfinite(v) and v > tolerancia / 2.0 for v in soroll.values())),
        "tolerancia": tolerancia,
        "referencia": int(referencia),
    }


# Dades


def carrega_f1(lim: dict) -> pl.DataFrame:
    """Files anteriors al final de la validació de F1, ordenades per id_transaccio."""
    from tfm_aml.eda.comu import carrega_taula

    dades = (
        carrega_taula()
        .select(*matriu.COLUMNES_ENTRADA, "is_laundering", "id_intent", "tipologia")
        .filter(pl.col("timestamp") < lim["final_validacio"])
        .sort("id_transaccio")
    )
    if dades.height == 0 or dades["timestamp"].max() >= lim["final_validacio"]:
        raise AssertionError("L'experiment de delta no pot veure files posteriors a F1.")
    return dades


def executa(
    dades: pl.DataFrame,
    lim: dict,
    finestres,
    deltas,
    llavors=LLAVORS,
    arbres=ARBRES,
    hores_banc=HORES_BANC,
    dispositiu="cuda",
) -> dict:
    from tfm_aml.avaluacio.ablacio import nou_model, puntua
    from tfm_aml.avaluacio.context import codis_tipologia

    t = dades["timestamp"]
    entrenament = np.flatnonzero(
        ((t >= lim["inici_entrenament"]) & (t < lim["final_entrenament"])).to_numpy()
    )
    validacio = np.flatnonzero((t >= lim["final_entrenament"]).to_numpy())
    y = dades["is_laundering"].to_numpy().astype(np.int8)
    positius_e, positius_v = int(y[entrenament].sum()), int(y[validacio].sum())
    if positius_e < lim["minim_entrenament"] or positius_v < lim["minim_validacio"]:
        raise SystemExit(
            f"Positius insuficients a F1: entrenament {positius_e}, validació {positius_v}."
        )
    tipologia, noms = codis_tipologia(dades)
    amb_intent = dades["id_intent"].is_not_null().to_numpy()
    dies = (lim["final_validacio"] - lim["final_entrenament"]).total_seconds() / 86400.0
    segons = t.dt.epoch("s").to_numpy()
    columnes = matriu.columnes_variables(finestres)
    entrada = dades.select(matriu.COLUMNES_ENTRADA)
    banc = entrada.filter(pl.col("timestamp") < lim["origen"] + timedelta(hours=hores_banc))
    meta = {
        "files": dades.height,
        "files_entrenament": int(len(entrenament)),
        "files_validacio": int(len(validacio)),
        "positius_entrenament": positius_e,
        "positius_validacio": positius_v,
        "dies_validacio": dies,
        "dades_fins_a": lim["final_validacio"].strftime("%Y-%m-%d %H:%M"),
        "tipologies": noms,
        "llavors": llavors,
        "arbres": arbres,
        "files_banc": banc.height,
        "dispositiu": dispositiu,
    }
    resultats = {}
    for delta in deltas:
        inici = time.perf_counter()
        m = ml.construeix_per_lots(entrada, finestres, delta)
        if not np.array_equal(m["id_transaccio"].to_numpy(), dades["id_transaccio"].to_numpy()):
            raise AssertionError("La matriu no està alineada amb les files.")
        x = m.select(columnes).to_numpy()
        del m
        segons_matriu = time.perf_counter() - inici
        registres, model_banc = [], None
        for llavor in range(llavors):
            model = nou_model(y[entrenament], llavor, arbres, dispositiu)
            model.fit(x[entrenament], y[entrenament], verbose=False)
            s = puntua(model, x[validacio])
            if model_banc is None:
                model_banc = model
            llindars = ajusta_llindars(s, y[validacio], dies)
            estadistics = Puntuacions(
                s, y[validacio], amb_intent[validacio], tipologia[validacio], None, noms
            ).estadistics(dies=dies, llindars=llindars, pressupostos=PRESSUPOSTOS)
            latencia = latencia_detectats(
                segons[validacio], s, y[validacio], llindars["k240"], delta
            )
            lot = vista_lot(segons[validacio], s, y[validacio], delta)
            registres.append(
                {
                    **{k: float(v) for k, v in estadistics.items()},
                    **latencia,
                    **{"lot_" + k: v for k, v in lot.items()},
                }
            )
            registre.info(
                f"  delta {delta} s, llavor {llavor}: lift {estadistics['lift']:.1f}, recall a 240 "
                f"{estadistics['recall240']:.3f}, espera mitjana "
                f"{latencia['espera_mitjana_s']:.0f} s"
            )
        del x
        inici = time.perf_counter()
        servei = ml.serveix(banc, finestres, delta, model_banc)
        segons_servei = time.perf_counter() - inici
        rendiment = {
            "segons": segons_servei,
            "tx_per_s": banc.height / segons_servei if segons_servei > 0 else float("nan"),
            "lots": int(len(servei["mides"])),
            "p95_lot_s": float(np.percentile(servei["temps"], 95)) if len(servei["temps"]) else 0.0,
        }
        resultats[delta] = {
            "per_llavor": registres,
            "resum": resumeix(registres),
            "rendiment": rendiment,
            "segons_matriu": segons_matriu,
        }
        registre.info(
            f"  delta {delta} s: matriu {segons_matriu:.0f} s; servei "
            f"{rendiment['tx_per_s']:.0f} transaccions per segon, p95 per lot "
            f"{rendiment['p95_lot_s'] * 1000:.1f} ms"
        )
    resum = {d: r["resum"] for d, r in resultats.items()}
    return {
        "meta": meta,
        "deltas": resultats,
        "decisio": decideix(resum) if ml.DELTA_REFERENCIA in resum else None,
    }


# Sortides


def taula(res: dict) -> pl.DataFrame:
    files = []
    decisio = res["decisio"]
    for delta, r in res["deltas"].items():
        resum, rendiment = r["resum"], r["rendiment"]
        fila = {
            "delta_s": delta,
            "lots_banc": rendiment["lots"],
            "tx_per_s": rendiment["tx_per_s"],
            "p95_lot_s": rendiment["p95_lot_s"],
        }
        for k in resum:
            fila[k] = resum[k]["mitjana"]
        for k in CLAUS_DECISIO:
            fila[k + "_desviacio"] = resum[k]["desviacio"]
        if decisio is not None:
            for k in CLAUS_DECISIO:
                fila["relatiu_" + k] = decisio["relatius"][delta][k]
            fila["admissible"] = decisio["admissibles"][delta]
        files.append(fila)
    return pl.DataFrame(files, infer_schema_length=None)


def informa(res: dict) -> None:
    m, decisio = res["meta"], res["decisio"]
    registre.info(
        f"Dades: {m['files']} files anteriors a {m['dades_fins_a']}; entrenament "
        f"{m['files_entrenament']} ({m['positius_entrenament']} positius); validació "
        f"{m['files_validacio']} ({m['positius_validacio']} positius, {m['dies_validacio']:.2f} "
        f"dies); {m['llavors']} llavors i {m['arbres']} arbres a {m['dispositiu']}"
    )
    registre.info("Precisió a la validació de F1 (mitjana entre llavors):")
    for delta, r in res["deltas"].items():
        s = r["resum"]
        relatius = decisio["relatius"][delta] if decisio else {}
        admissible = "admissible" if decisio and decisio["admissibles"][delta] else "NO admissible"
        registre.info(
            f"  delta {delta} s: lift {s['lift']['mitjana']:.1f}; AP {s['ap']['mitjana']:.4f}; "
            f"recall a 240 {s['recall240']['mitjana']:.3f}; precisió a 240 "
            f"{s['precisio240']['mitjana']:.4f}; recall a 1000 {s['recall1000']['mitjana']:.3f}; "
            f"relatius: recall {relatius.get('recall240', float('nan')):.3f} i lift "
            f"{relatius.get('lift', float('nan')):.3f}; {admissible}"
        )
    if decisio:
        soroll = ", ".join(f"{k} {v:.3f}" for k, v in decisio["soroll_referencia"].items())
        registre.info(
            f"Soroll entre llavors del delta de referència (desviació relativa): {soroll}"
        )
        if decisio["avis_soroll"]:
            registre.info(
                "  AVÍS: el soroll entre llavors supera la meitat de la tolerància; la regla no "
                "discrimina bé."
            )
    if m["tipologies"]:
        registre.info("Recall a 240 alertes per dia per tipologia:")
        for delta, r in res["deltas"].items():
            buit = {"mitjana": float("nan")}
            valors = ", ".join(
                f"{t} {r['resum'].get('recall240_tipologia_' + t, buit)['mitjana']:.3f}"
                for t in m["tipologies"]
            )
            registre.info(f"  delta {delta} s: {valors}")
    registre.info(
        "Latència de detecció dels positius detectats al llindar k240 (espera fins al tancament "
        "del lot) i rendiment:"
    )
    for delta, r in res["deltas"].items():
        s, rendiment = r["resum"], r["rendiment"]
        registre.info(
            f"  delta {delta} s: {s['detectats']['mitjana']:.0f} detectats; espera mitjana "
            f"{s['espera_mitjana_s']['mitjana']:.0f} s i p95 {s['espera_p95_s']['mitjana']:.0f} s; "
            f"{rendiment['tx_per_s']:.0f} transaccions per segon; p95 per lot "
            f"{rendiment['p95_lot_s'] * 1000:.1f} ms; total p95 "
            f"{s['espera_p95_s']['mitjana'] + rendiment['p95_lot_s']:.1f} s"
        )
    registre.info("Vista de lot (puntuació = màxim; etiqueta = hi ha algun positiu):")
    for delta, r in res["deltas"].items():
        s = r["resum"]
        registre.info(
            f"  delta {delta} s: {s['lot_n']['mitjana']:.0f} lots; prevalença "
            f"{s['lot_prevalenca']['mitjana']:.3f}; AUC {s['lot_auc']['mitjana']:.3f}; AP "
            f"{s['lot_ap']['mitjana']:.3f}; localitza {s['lot_localitza']['mitjana']:.3f}"
        )
    if decisio:
        registre.info(
            f"Delta d'operació (regla {DECISIO}: el més gran amb recall i lift dins del "
            f"{100 * decisio['tolerancia']:.0f} % dels de {decisio['referencia']} s): "
            f"{decisio['operacio']} s"
        )


def desa(res: dict) -> None:
    RUTA_MICROLOTS.mkdir(parents=True, exist_ok=True)
    taula(res).write_csv(RUTA_MICROLOTS / "sensibilitat_delta.csv")
    (RUTA_MICROLOTS / "sensibilitat_delta.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    decisio, m = res["decisio"], res["meta"]
    configuracio = {
        "versio": 1,
        "estat": "delta_triat",
        "delta_referencia_s": ml.DELTA_REFERENCIA,
        "delta_s": decisio["operacio"],
        "decisio": DECISIO,
        "tolerancia": decisio["tolerancia"],
        "claus": list(CLAUS_DECISIO),
        "regla": (
            "el delta més gran tal que ell i tots els més petits mantenen el recall a 240 i el "
            "lift dins de la tolerància"
        ),
        "evidencia": {
            "plec": "F1",
            "dades_fins_a": m["dades_fins_a"],
            "llavors": m["llavors"],
            "arbres": m["arbres"],
            "dispositiu": m["dispositiu"],
            "relatius": {
                str(k): {a: round(float(c), 4) for a, c in v.items()}
                for k, v in decisio["relatius"].items()
            },
            "admissibles": {str(k): v for k, v in decisio["admissibles"].items()},
            "soroll_referencia": {
                a: round(float(c), 4) for a, c in decisio["soroll_referencia"].items()
            },
        },
    }
    RUTA_CONFIG.write_text(
        yaml.safe_dump(configuracio, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def delta(arguments: list[str]) -> int:
    """Tasca «bloc4 delta»."""
    lector = argparse.ArgumentParser(prog="bloc4 delta")
    lector.add_argument("--llavors", type=int, default=LLAVORS)
    lector.add_argument("--arbres", type=int, default=ARBRES)
    lector.add_argument("--deltas", default=",".join(str(x) for x in ml.DELTAS))
    lector.add_argument("--hores-banc", type=float, default=HORES_BANC)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    assegura_registrada(DECISIO)
    deltas = [ml.comprova_delta(int(x)) for x in opcions.deltas.split(",")]
    if ml.DELTA_REFERENCIA not in deltas:
        raise SystemExit(f"Cal incloure el delta de referència ({ml.DELTA_REFERENCIA} s).")
    lim = limits(protocol_congelat())
    finestres = especificacio.finestres()
    registre.info(
        f"Deltas {deltas}; finestres {list(finestres)}; F1: entrenament de "
        f"{lim['inici_entrenament']} a {lim['final_entrenament']}, validació fins a "
        f"{lim['final_validacio']}"
    )
    res = executa(
        carrega_f1(lim),
        lim,
        finestres,
        deltas,
        opcions.llavors,
        opcions.arbres,
        opcions.hores_banc,
        opcions.dispositiu,
    )
    informa(res)
    desa(res)
    registre.info(
        f"Escrit: {RUTA_MICROLOTS / 'sensibilitat_delta.csv'}, sensibilitat_delta.json i "
        f"{RUTA_CONFIG}"
    )
    return 0
