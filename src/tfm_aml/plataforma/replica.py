"""Bloc 10a (D26): rèplica en flux del plec F3 amb e4_s6, l'E6 i comb_s6_e6.

  bloc10 replica              lots d'un minut: els tres models, paritat i latència per etapa
  bloc10 replica --delta 900  només e4_s6 (l'E6 només es defineix amb lots d'un minut)

La rèplica llegeix les transaccions en ordre, sense etiquetes, des del primer dia: el motor de
servei del Bloc 4b manté l'estat de les variables d'e4_s6 i gnn_flux.EstatGnn el de l'E6 (ports
de tot l'historial i memòria de 24 h). Cada lot es puntua amb l'estat anterior i després s'hi
incorpora. Només es puntuen les transaccions de prova del plec. Les etiquetes només s'usen al
final, per avaluar.

Decisió d'alerta: puntuació crua de cada model (z a la combinació) per sobre del seu llindar k240
de validació. Paritat (regla AG): amb lots d'un minut, les probabilitats d'e4_s6 i de l'E6 han de
coincidir amb les desades (rtol 1e-5, atol 1e-6) i comb_s6_e6 ha de prendre la mateixa decisió a
totes les files.
"""

import argparse
import json
import time

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.plataforma.especificacio import (
    ESPECIFICACIO_D26,
    REFERENCIA_BLOC11,
    RUTA_INFORMES_PLATAFORMA,
    RUTA_PAQUET,
    SERVIT,
    signatura_d26,
)

registre = missatges.obte(__name__)

ETAPES = (
    "variables",
    "e4_puntuacio",
    "gnn_preparacio",
    "gnn_puntuacio",
    "combinacio",
    "calibratge",
    "actualitzacio",
)
ETAPES_MODEL = {
    "e4_s6": ("variables", "e4_puntuacio", "calibratge"),
    "e6": ("gnn_preparacio", "gnn_puntuacio"),
    SERVIT: ETAPES[:-1],
}
RTOL, ATOL = ESPECIFICACIO_D26["paritat"]["rtol"], ESPECIFICACIO_D26["paritat"]["atol"]


def logit_f32(p) -> np.ndarray:
    """El logit de complements_e6.logit_estandard, a partir de probabilitats float32."""
    x = np.clip(np.asarray(p, np.float32).astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(x) - np.log1p(-x)


def combina(p4, p6, man: dict) -> np.ndarray:
    a, b = man[SERVIT]["e4_s6"], man[SERVIT]["e6"]
    za = (logit_f32(p4) - a["mitjana"]) / a["desviacio"]
    zb = (logit_f32(p6) - b["mitjana"]) / b["desviacio"]
    return (za + zb) / 2


class Servei:
    """Models del paquet carregats per servir."""

    def __init__(self, man: dict, dispositiu: str, amb_gnn: bool):
        from tfm_aml.models import gbdt
        from tfm_aml.models.calibratge import carrega
        from tfm_aml.plataforma.paquet import FITXERS

        self.man = man
        self.e4 = gbdt.de_bytes((RUTA_PAQUET / FITXERS["e4_s6"]).read_bytes())
        self.arbres = man["e4_s6"]["arbres"]
        self.cal_e4 = carrega(RUTA_PAQUET / FITXERS["calibrador_e4_s6"])
        self.cal_comb = carrega(RUTA_PAQUET / FITXERS["calibrador_comb_s6_e6"])
        self.gnn = estat_gnn(man, dispositiu) if amb_gnn else None


def estat_gnn(man: dict, dispositiu: str):
    import torch

    from tfm_aml.models.e6 import arquitectura_e6, dades_e6
    from tfm_aml.models.gnn import Configuracio
    from tfm_aml.plataforma.gnn_flux import EstatGnn, aplica_atributs
    from tfm_aml.plataforma.paquet import FITXERS

    c = dict(man["e6"]["configuracio"])
    c["veins"] = tuple(c["veins"])
    conf = Configuracio(**c)
    atributs = json.loads((RUTA_PAQUET / FITXERS["atributs_e6"]).read_text(encoding="utf-8"))
    noms = man["e6"]["grup1"]
    amplada = aplica_atributs(np.zeros((1, len(noms))), noms, atributs).shape[1]
    arq = arquitectura_e6()
    buides = dades_e6(torch.zeros((1, amplada), device=dispositiu), np.ones(1), np.ones(1))
    xarxa = arq.fabrica(buides, conf, 0, dispositiu)
    desat = torch.load(RUTA_PAQUET / FITXERS["e6"], map_location=dispositiu)
    xarxa.load_state_dict(desat["estat"])
    xarxa.eval()
    return EstatGnn(xarxa, conf, arq, atributs, man["e6"]["grup1"], dispositiu)


class Cronometre:
    def __init__(self):
        self.temps = dict.fromkeys(ETAPES, 0.0)
        self.inici = time.perf_counter()

    def marca(self, etapa: str) -> None:
        ara = time.perf_counter()
        self.temps[etapa] += ara - self.inici
        self.inici = ara


def entrada(ctx, plec):
    from tfm_aml.eda.comu import carrega_taula
    from tfm_aml.variables import matriu

    taula = carrega_taula().select(*matriu.COLUMNES_ENTRADA).sort("id_transaccio")
    if taula.height != len(ctx.y):
        raise SystemExit("La taula d'entrada no té les mateixes files que el context.")
    if not np.array_equal(taula["id_transaccio"].to_numpy(), np.arange(taula.height)):
        raise SystemExit("Els identificadors de transacció no són la fila del context.")
    final = taula["timestamp"][int(plec.prova.max())]
    return taula.filter(pl.col("timestamp") <= final)


def puntua_lot(servei: Servei, ids, x, cols: dict, sel, rellotge: Cronometre) -> dict:
    """Puntuacions de les files seleccionades d'un lot (l'E6 ja preparat)."""
    import torch

    from tfm_aml.models import gbdt
    from tfm_aml.models.calibratge import aplica

    p4 = gbdt.puntua(servei.e4, x[sel][:, cols["e4"]], servei.arbres).astype(np.float32)
    rellotge.marca("e4_puntuacio")
    sortida = {"id": ids[sel], "e4_s6": p4}
    if servei.gnn is not None:
        lg = servei.gnn.logits(sel)
        sortida["e6"] = torch.sigmoid(torch.as_tensor(lg, dtype=torch.float32)).numpy()
        rellotge.marca("gnn_puntuacio")
        sortida[SERVIT] = combina(p4, sortida["e6"], servei.man)
        rellotge.marca("combinacio")
        sortida["cal_" + SERVIT] = aplica(servei.cal_comb, sortida[SERVIT])
    sortida["cal_e4_s6"] = aplica(servei.cal_e4, p4)
    rellotge.marca("calibratge")
    return sortida


def recorre(taula, delta: int, servei: Servei, prova_ids, inici_s: int) -> dict:
    """Bucle de servei de tota la història fins al final de la prova."""
    from tfm_aml.variables import especificacio, microlots

    motor = microlots.MotorServei(especificacio.finestres(), delta)
    cols = {"e4": [motor.columnes.index(c) for c in servei.man["e4_s6"]["columnes"]]}
    if servei.gnn is not None:
        cols["g1"] = [motor.columnes.index(c) for c in servei.man["e6"]["grup1"]]
    trossos, lots, n = [], [], 0
    inici = time.perf_counter()
    for b, lot in microlots.lots(taula, delta):
        rellotge = Cronometre()
        ids, x = motor.variables(lot, b)
        rellotge.marca("variables")
        sel = np.isin(ids, prova_ids)
        if servei.gnn is not None:
            ordenat = lot.sort("id_transaccio")
            servei.gnn.prepara(
                ids,
                ordenat["compte_origen"].to_list(),
                ordenat["compte_desti"].to_list(),
                (b - inici_s) // 60,
                x[:, cols["g1"]],
            )
            rellotge.marca("gnn_preparacio")
        if sel.any():
            p = puntua_lot(servei, ids, x, cols, sel, rellotge)
            segons = ordenat_segons(lot, sel)
            p["espera_s"] = (b + delta) - segons
            trossos.append(p)
        if servei.gnn is not None:
            servei.gnn.actualitza()
        motor.actualitza()
        rellotge.marca("actualitzacio")
        n += len(ids)
        if sel.any():
            lots.append({"files": int(sel.sum()), **rellotge.temps})
    claus = trossos[0].keys() if trossos else []
    return {
        "puntuacions": {k: np.concatenate([t[k] for t in trossos]) for k in claus},
        "lots": lots,
        "files_processades": n,
        "segons": time.perf_counter() - inici,
    }


def ordenat_segons(lot: pl.DataFrame, sel) -> np.ndarray:
    return lot.sort("id_transaccio")["timestamp"].dt.epoch("s").to_numpy()[sel]


def metriques(s, y, llindar: float, dies: float, pi_ref: float) -> dict:
    from tfm_aml.avaluacio.metriques import Puntuacions

    alerta = np.asarray(s, np.float64) >= llindar
    encerts = int(np.logical_and(alerta, y == 1).sum())
    n = int(alerta.sum())
    return {
        "alertes": n,
        "alertes_dia": n / dies,
        "encerts": encerts,
        "precisio": encerts / n if n else float("nan"),
        "recall": encerts / int(y.sum()),
        "us_capacitat": (n / dies) / 240,
        "ap_std": Puntuacions(np.asarray(s, np.float64), y).estadistics(pi_ref=pi_ref)["ap_std"],
    }


def paritat(r: dict, desades: dict, llindars: dict) -> dict:
    sortida = {}
    for m in ("e4_s6", "e6"):
        if m in r:
            dif = float(np.max(np.abs(r[m].astype(np.float64) - desades[m].astype(np.float64))))
            sortida[m] = {
                "correcta": bool(np.allclose(r[m], desades[m], rtol=RTOL, atol=ATOL)),
                "diferencia_maxima": dif,
            }
    if SERVIT in r:
        k = llindars[SERVIT]
        mateixes = np.array_equal(r[SERVIT] >= k, desades[SERVIT] >= k)
        sortida[SERVIT] = {
            "correcta": bool(mateixes),
            "decisions_diferents": int(np.sum((r[SERVIT] >= k) != (desades[SERVIT] >= k))),
            "diferencia_maxima_z": float(np.max(np.abs(r[SERVIT] - desades[SERVIT]))),
        }
    return sortida


def latencia(lots: list, espera, models) -> dict:
    t = {e: np.array([lot[e] for lot in lots]) * 1000 for e in ETAPES}
    files = np.array([lot["files"] for lot in lots])
    total = sum(t.values())
    sortida = {
        "etapes_ms": {e: percentils(v) for e, v in t.items()},
        "lot_total_ms": percentils(total),
        "espera_mitjana_s": float(np.mean(espera)),
        "decisio_p95_s": float(np.percentile(espera, 95) + np.percentile(total, 95) / 1000),
        "model_ms_lot": {},
        "model_us_transaccio": {},
    }
    for m in models:
        v = sum(t[e] for e in ETAPES_MODEL[m])
        sortida["model_ms_lot"][m] = percentils(v)
        sortida["model_us_transaccio"][m] = float(1000 * v.sum() / files.sum())
    return sortida


def percentils(v) -> dict:
    return {
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def replica(arguments: list[str]) -> int:
    """Tasca «bloc10 replica»."""
    lector = argparse.ArgumentParser(prog="bloc10 replica")
    lector.add_argument("--delta", type=int, default=60, choices=ESPECIFICACIO_D26["deltes_e4_s6"])
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    from tfm_aml.models import e5, gnn
    from tfm_aml.models.escala import assegura_especificacio
    from tfm_aml.models.paritat import context_prova
    from tfm_aml.plataforma.paquet import carrega_manifest, plec_f3, puntuacions_desades

    assegura_especificacio("D26", signatura_d26())
    man = carrega_manifest()
    amb_gnn = opcions.delta == 60
    disp = e5.dispositiu(opcions.dispositiu) if amb_gnn else "cpu"
    gnn.prepara_determinisme()
    ctx, plecs, pi_ref = context_prova()
    plec = plec_f3(plecs)
    servei = Servei(man, disp, amb_gnn)
    taula = entrada(ctx, plec)
    inici_s = int(pl.Series([ctx.inici]).dt.epoch("s")[0])
    r = recorre(taula, opcions.delta, servei, np.sort(plec.prova), inici_s)
    resum = avalua(r, man, ctx, plec, pi_ref, opcions.delta, puntuacions_desades)
    escriu(resum, r, opcions.delta)
    return 0


def avalua(r, man, ctx, plec, pi_ref, delta, puntuacions_desades) -> dict:
    p = r["puntuacions"]
    if not np.array_equal(p["id"], np.sort(plec.prova)):
        raise SystemExit("Les transaccions puntuades no són les de prova del plec.")
    y = ctx.y[p["id"]]
    dies = (ctx.hores[plec.prova].max() - ctx.hores[plec.prova].min()) / 24.0
    models = [m for m in ("e4_s6", "e6", SERVIT) if m in p]
    desades = {m: np.asarray(puntuacions_desades(m)["prova"]) for m in models}
    resum = {
        "delta_s": delta,
        "signatura_d26": signatura_d26(),
        "files_processades": r["files_processades"],
        "segons": r["segons"],
        "files_prova": int(len(y)),
        "positius_prova": int(y.sum()),
        "dies": dies,
        "paritat": paritat(p, desades, man["llindars_k240"]) if delta == 60 else None,
        "models": {m: metriques(p[m], y, man["llindars_k240"][m], dies, pi_ref) for m in models},
        "latencia": latencia(r["lots"], p["espera_s"], models),
        "referencia_bloc11": REFERENCIA_BLOC11[delta],
    }
    e4 = resum["models"]["e4_s6"]
    ref = REFERENCIA_BLOC11[delta]
    resum["coincideix_bloc11"] = bool(
        e4["alertes"] == ref["alertes"]
        and abs(e4["precisio"] - ref["precisio"]) < 1e-9
        and abs(e4["ap_std"] - ref["ap_std"]) < 1e-6
    )
    return resum


def escriu(resum: dict, r: dict, delta: int) -> None:
    RUTA_INFORMES_PLATAFORMA.mkdir(parents=True, exist_ok=True)
    ruta = RUTA_INFORMES_PLATAFORMA / f"replica_d{delta}.json"
    ruta.write_text(json.dumps(resum, indent=2), encoding="utf-8")
    pl.DataFrame(r["puntuacions"]).write_parquet(
        RUTA_INFORMES_PLATAFORMA / f"puntuacions_d{delta}.parquet"
    )
    registre.info(
        f"Rèplica amb lots de {delta} s: {resum['files_processades']} transaccions en "
        f"{resum['segons']:.0f} s; prova {resum['files_prova']} "
        f"({resum['positius_prova']} positius)"
    )
    for m, v in resum["models"].items():
        registre.info(
            f"  {m}: {v['alertes']} alertes ({v['alertes_dia']:.0f} al dia, capacitat "
            f"{v['us_capacitat']:.0%}), precisió {v['precisio']:.3f}, recall {v['recall']:.3f}, AP "
            f"estandarditzada {v['ap_std']:.4f}"
        )
    if resum["paritat"] is not None:
        for m, v in resum["paritat"].items():
            detall = (
                f"diferència màxima {v['diferencia_maxima']:.1e}"
                if "diferencia_maxima" in v
                else f"{v['decisions_diferents']} decisions diferents, diferència màxima de z "
                f"{v['diferencia_maxima_z']:.1e}"
            )
            registre.info(f"  regla AG ({m}): {'[OK]' if v['correcta'] else '[FALLA]'}, {detall}")
    lat = resum["latencia"]
    registre.info(
        "  latència per lot (p95, ms): "
        + "; ".join(f"{e} {v['p95']:.1f}" for e, v in lat["etapes_ms"].items() if v["max"] > 0)
        + f"; total {lat['lot_total_ms']['p95']:.1f}"
    )
    for m, v in lat["model_ms_lot"].items():
        registre.info(
            f"  {m}: {v['p50']:.1f} ms per lot (p50), {v['p95']:.1f} (p95); "
            f"{lat['model_us_transaccio'][m]:.0f} µs per transacció"
        )
    compleix = lat["decisio_p95_s"] <= ESPECIFICACIO_D26["criteri_latencia_s"]
    etiqueta = ("[OK]" if compleix else "[FALLA]") if delta == 60 else "descriptiu"
    nom = "regla AH" if delta == 60 else "e4_s6"
    registre.info(
        f"  {nom}: temps fins a la decisió (p95) {lat['decisio_p95_s']:.1f} s ({etiqueta})"
    )
    antic = "coincideix" if resum["coincideix_bloc11"] else "no coincideix"
    registre.info(f"  e4_s6 contra el Bloc 11 antic: {antic}")
    registre.info(f"Escrit: {ruta}")
