"""Bloc 10b (D15 i D27): sistema complet de la plataforma.

  bloc10 sistema                 rèplica completa i ràpida del plec F3 amb lots d'un minut: models,
                                 regles E0, patrons injectats, base de dades, avaluació i regles
                                 AJ i AK de D27
  bloc10 directe [--velocitat]   la mateixa plataforma en marxa: un simulador escriu cada minut
                                 les transaccions noves a la base de dades, el servei les processa
                                 i el quadre de comandament (http://localhost:8050) es refresca sol
  bloc10 quadre                  serveix el quadre d'una execució ja feta

Components (fase 8 de la memòria): simulador, servei de processament (motor de variables del
Bloc 4b, estat de l'E6, e4_s6, l'E6, comb_s6_e6 i calibratge), motor de regles E0 (D10),
explicació de les alertes, base de dades SQLite i quadre de comandament. Avaluació (fase 9):
paritat, latència de cada etapa, patrons injectats, cost dels errors i ús de la capacitat. Les
etiquetes només s'usen al final, per avaluar; el quadre en directe no les mostra.
"""

import argparse
import json
import time
from collections import deque

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.plataforma import bd
from tfm_aml.plataforma import explicacio as ex
from tfm_aml.plataforma.especificacio import (
    ESPECIFICACIO_D15,
    RUTA_INFORMES_PLATAFORMA,
    RUTA_PAQUET,
    SERVIT,
    signatura_d27,
)

registre = missatges.obte(__name__)

DECISIO = "D27"
MINUT = 60
FINESTRA_CONTEXT = 1440


class Rellotge:
    """Temps de cada etapa d'un lot."""

    def __init__(self):
        self.temps = dict.fromkeys(bd.ETAPES, 0.0)
        self.inici = time.perf_counter()

    def marca(self, etapa: str) -> None:
        ara = time.perf_counter()
        self.temps[etapa] += ara - self.inici
        self.inici = ara


class Sistema:
    """Servei de processament: un lot cada vegada, amb l'estat anterior."""

    def __init__(self, man, servei, regles_spec, con, objectiu, patro_de, inici_s: int):
        from tfm_aml.models.regles import columnes_necessaries
        from tfm_aml.variables import especificacio, microlots

        self.man, self.servei, self.regles, self.con = man, servei, regles_spec, con
        self.objectiu = np.sort(np.asarray(objectiu, np.int64))
        self.patro_de, self.inici_s = patro_de, inici_s
        self.motor = microlots.MotorServei(especificacio.finestres(), MINUT)
        c = self.motor.columnes
        self.cols = {
            "e4": [c.index(n) for n in man["e4_s6"]["columnes"]],
            "g1": [c.index(n) for n in man["e6"]["grup1"]],
        }
        self.noms_e4 = list(man["e4_s6"]["columnes"])
        necessaries = columnes_necessaries(regles_spec)
        self.regles_x = [n for n in necessaries if n in c]
        self.regles_fila = [n for n in necessaries if n not in c]
        self.llindars = man["llindars_k240"]
        self.escala = {m: man[SERVIT][m]["desviacio"] for m in ("e4_s6", "e6")}
        self.context: dict = {}
        self.minuts_context: deque = deque()
        self.n_alerta = 0

    # Estat que es pot desar després de l'escalfament

    def estat(self) -> dict:
        g = self.servei.gnn
        return {
            "motor": self.motor,
            "gnn": (g.codis, g.ports_entrada, g.ports_sortida, g.memoria),
            "context": (self.context, self.minuts_context),
        }

    def recupera(self, estat: dict) -> None:
        g = self.servei.gnn
        self.motor = estat["motor"]
        g.codis, g.ports_entrada, g.ports_sortida, g.memoria = estat["gnn"]
        self.context, self.minuts_context = estat["context"]

    # Context de les explicacions (transaccions de les últimes 24 h)

    def recorda(self, minut: int, ordenat: pl.DataFrame) -> None:
        ids = ordenat["id_transaccio"].to_list()
        files = zip(
            ids,
            ordenat["timestamp"].dt.strftime("%Y-%m-%d %H:%M").to_list(),
            ordenat["compte_origen"].to_list(),
            ordenat["compte_desti"].to_list(),
            ordenat["import_pagat_usd"].to_list(),
            ordenat["payment_format"].to_list(),
            strict=True,
        )
        for f in files:
            self.context[f[0]] = f[1:]
        self.minuts_context.append((minut, ids))
        while self.minuts_context and self.minuts_context[0][0] < minut - FINESTRA_CONTEXT:
            for i in self.minuts_context.popleft()[1]:
                self.context.pop(i, None)

    def descriu_context(self, i: int) -> str:
        f = self.context.get(i)
        if f is None:
            return f"transacció {i}"
        return f"transacció del {f[0]}: {f[1]} a {f[2]}, {ex.text_import(f[3])} USD, {f[4]}"

    # Un lot

    def processa(self, b: int, lot: pl.DataFrame) -> None:
        rellotge = Rellotge()
        ids, x = self.motor.variables(lot, b)
        rellotge.marca("variables")
        ordenat = lot.sort("id_transaccio")
        minut = (b - self.inici_s) // MINUT
        self.servei.gnn.prepara(
            ids,
            ordenat["compte_origen"].to_list(),
            ordenat["compte_desti"].to_list(),
            minut,
            x[:, self.cols["g1"]],
        )
        self.recorda(minut, ordenat)
        rellotge.marca("gnn_preparacio")
        pos = np.searchsorted(self.objectiu, ids)
        sel = self.objectiu[np.minimum(pos, len(self.objectiu) - 1)] == ids
        if sel.any():
            self.puntua(b, ids, x, ordenat, sel, rellotge)
        self.servei.gnn.actualitza()
        self.motor.actualitza()
        rellotge.marca("actualitzacio")
        if sel.any():
            t = rellotge.temps
            espera = float(np.mean((b + MINUT) - ordenat["timestamp"].dt.epoch("s").to_numpy()))
            self.con.execute(
                f"INSERT INTO lots VALUES ({', '.join('?' * (len(bd.ETAPES) + 6))})",
                (
                    b,
                    time.strftime("%Y-%m-%d %H:%M", time.gmtime(b)),
                    len(ids),
                    int(sel.sum()),
                    *[t[e] for e in bd.ETAPES],
                    sum(t.values()),
                    espera,
                ),
            )
            self.con.commit()

    def puntua(self, b, ids, x, ordenat, sel, rellotge) -> None:
        from tfm_aml.models import regles
        from tfm_aml.plataforma.replica import puntua_lot

        p = puntua_lot(self.servei, ids, x, self.cols, sel, rellotge)
        files = ordenat.filter(pl.Series(sel))
        taula_regles = files.select(self.regles_fila).hstack(
            pl.DataFrame(
                x[sel][:, [self.motor.columnes.index(n) for n in self.regles_x]],
                schema=self.regles_x,
                orient="row",
            )
        )
        activacions = regles.activa(taula_regles, self.regles)
        p["punts_regles"] = regles.puntua(activacions, self.regles).astype(np.float32)
        p["alerta_regles"] = activacions.any(axis=1)
        rellotge.marca("regles")
        raons = self.explica(b, ids, x, sel, p)
        rellotge.marca("explicacio")
        self.desa(b, files, p, activacions, raons)
        rellotge.marca("emmagatzematge")

    def explica(self, b, ids, x, sel, p) -> list:
        """(model, posició dins de la selecció, raons) de cada alerta del lot."""
        k = self.llindars
        posicions = np.flatnonzero(sel)
        x_e4 = x[sel][:, self.cols["e4"]]
        sortida = []
        alertes_comb = np.flatnonzero(p[SERVIT] >= k[SERVIT])
        alertes_e4 = np.flatnonzero(p["e4_s6"] >= k["e4_s6"])
        tots = np.union1d(alertes_comb, alertes_e4)
        if not len(tots):
            return sortida
        phi = dict(zip(tots.tolist(), ex.contribucions_e4(self.servei, x_e4[tots]), strict=True))
        n_graf = len(self.servei.gnn.ids_graf)
        for j in alertes_comb.tolist():
            fila_graf = n_graf - len(ids) + int(posicions[j])
            context, delta = ex.oclusio_e6(self.servei, fila_graf)
            raons = ex.raons_comb(
                self.noms_e4, x_e4[j], phi[j], context, delta, self.descriu_context, self.escala
            )
            sortida.append((SERVIT, j, raons))
        for j in alertes_e4.tolist():
            sortida.append(("e4_s6", j, ex.raons_e4(self.noms_e4, x_e4[j], phi[j])))
        return sortida

    def desa(self, b, files, p, activacions, raons) -> None:
        k = self.llindars
        ids = p["id"]
        patro = [self.patro_de.get(int(i)) for i in ids]
        espera = (b + MINUT) - files["timestamp"].dt.epoch("s").to_numpy()
        self.con.executemany(
            "INSERT INTO puntuades VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    int(ids[i]),
                    b,
                    ts,
                    o,
                    d,
                    float(imp),
                    fmt,
                    float(p["e4_s6"][i]),
                    float(p["e6"][i]),
                    float(p[SERVIT][i]),
                    float(p["cal_" + SERVIT][i]),
                    int(p[SERVIT][i] >= k[SERVIT]),
                    int(p["e4_s6"][i] >= k["e4_s6"]),
                    int(p["e6"][i] >= k["e6"]),
                    int(p["alerta_regles"][i]),
                    float(p["punts_regles"][i]),
                    patro[i],
                    float(espera[i]),
                )
                for i, (ts, o, d, imp, fmt) in enumerate(
                    zip(
                        files["timestamp"].dt.strftime("%Y-%m-%d %H:%M").to_list(),
                        files["compte_origen"].to_list(),
                        files["compte_desti"].to_list(),
                        files["import_pagat_usd"].to_list(),
                        files["payment_format"].to_list(),
                        strict=True,
                    )
                )
            ],
        )
        noms_regles = [r["id"] for r in self.regles["regles"]]
        for i, j in np.argwhere(activacions):
            self.con.execute(
                "INSERT INTO regles_activades VALUES (?,?)", (int(ids[i]), noms_regles[j])
            )
        for i in np.flatnonzero(p["alerta_regles"]):
            self.alerta(int(ids[i]), b, "regles", float(p["punts_regles"][i]), None, patro[i], [])
        for i in np.flatnonzero(p["e6"] >= k["e6"]):
            self.alerta(int(ids[i]), b, "e6", float(p["e6"][i]), None, patro[i], [])
        for model, j, r in raons:
            s = p[model][j]
            prob = p["cal_" + model][j]
            self.alerta(int(ids[j]), b, model, float(s), float(prob), patro[j], r)

    def alerta(self, i, b, model, puntuacio, probabilitat, patro, raons) -> None:
        self.n_alerta += 1
        self.con.execute(
            "INSERT INTO alertes VALUES (?,?,?,?,?,?,?,?,?)",
            (self.n_alerta, i, b, model, puntuacio, probabilitat, patro, None, None),
        )
        self.con.executemany(
            "INSERT INTO raons VALUES (?,?,?,?,?,?,?)",
            [
                (
                    self.n_alerta,
                    r_ + 1,
                    x["tipus"],
                    x["element"],
                    x["descripcio"],
                    x["valor"],
                    x["contribucio"],
                )
                for r_, x in enumerate(raons)
            ],
        )


# Preparació comuna


def prepara(dispositiu: str, injecta: bool, ruta_bd):
    from tfm_aml.models import e5, gnn
    from tfm_aml.models.escala import assegura_especificacio
    from tfm_aml.models.linies_base import assegura_regles_registrades
    from tfm_aml.models.paritat import context_prova
    from tfm_aml.models.regles import carrega
    from tfm_aml.plataforma import injeccio
    from tfm_aml.plataforma.paquet import carrega_manifest, plec_f3
    from tfm_aml.plataforma.replica import Servei, entrada

    assegura_especificacio(DECISIO, signatura_d27())
    man = carrega_manifest()
    regles_spec = carrega()
    assegura_regles_registrades(regles_spec)
    disp = e5.dispositiu(dispositiu)
    gnn.prepara_determinisme()
    ctx, plecs, pi_ref = context_prova()
    plec = plec_f3(plecs)
    taula = entrada(ctx, plec)
    inici = taula["timestamp"][int(plec.prova.min())]
    final = taula["timestamp"][int(plec.prova.max())]
    patro_de, patrons, objectiu = {}, [], plec.prova
    if injecta:
        inj, patro_de, patrons = injeccio.genera(inici, final, taula.height, taula.schema)
        taula = pl.concat([taula, inj]).sort("id_transaccio")
        objectiu = np.concatenate([plec.prova, np.array(sorted(patro_de), np.int64)])
    con = bd.obre(ruta_bd)
    for clau, v in (
        ("signatura_d27", signatura_d27()),
        ("inici_prova", inici.strftime("%Y-%m-%d %H:%M")),
        ("final_prova", final.strftime("%Y-%m-%d %H:%M")),
        ("llindars", json.dumps(man["llindars_k240"])),
        ("fase", "preparant"),
    ):
        bd.desa_valor(con, clau, v)
    con.commit()
    inici_s = int(pl.Series([ctx.inici]).dt.epoch("s")[0])
    servei = Servei(man, disp, True)
    sistema = Sistema(man, servei, regles_spec, con, objectiu, patro_de, inici_s)
    return {
        "man": man,
        "ctx": ctx,
        "plec": plec,
        "pi_ref": pi_ref,
        "taula": taula,
        "patrons": patrons,
        "con": con,
        "sistema": sistema,
        "inici": inici,
        "final": final,
    }


# Avaluació (etiquetes retrospectives)


def costos(encerts, alertes, positius, dies, raons) -> dict:
    sortida = {}
    for r in raons:
        fn, fp = positius - encerts, alertes - encerts
        sortida[f"r{r}"] = {
            "cost_dia": (r * fn + fp) / dies,
            "cost_relatiu": (r * fn + fp) / (r * positius) if positius else float("nan"),
        }
    return sortida


def avalua(e: dict) -> dict:
    from tfm_aml.plataforma.paquet import puntuacions_desades

    con, ctx, plec, man = e["con"], e["ctx"], e["plec"], e["man"]
    t = pl.read_database("SELECT * FROM puntuades WHERE patro IS NULL ORDER BY id", con)
    if not np.array_equal(t["id"].to_numpy(), np.sort(plec.prova)):
        raise SystemExit("Les transaccions originals puntuades no són les de prova del plec.")
    y = ctx.y[t["id"].to_numpy()]
    dies = (ctx.hores[plec.prova].max() - ctx.hores[plec.prova].min()) / 24.0
    resultat = {"files_prova": int(len(y)), "positius_prova": int(y.sum()), "dies": dies}
    resultat["paritat"] = paritat(t, man, puntuacions_desades)
    resultat["models"] = {}
    raons_cost = ESPECIFICACIO_D15["raons_cost"]
    for nom, col in (
        (SERVIT, "alerta_comb"),
        ("e4_s6", "alerta_e4"),
        ("e6", "alerta_e6"),
        ("regles", "alerta_regles"),
    ):
        a = t[col].to_numpy().astype(bool)
        tp, n = int(np.logical_and(a, y == 1).sum()), int(a.sum())
        resultat["models"][nom] = {
            "alertes": n,
            "alertes_dia": n / dies,
            "encerts": tp,
            "precisio": tp / n if n else float("nan"),
            "recall": tp / int(y.sum()),
            "us_capacitat": (n / dies) / ESPECIFICACIO_D15["capacitat_alertes_dia"],
            "costos": costos(tp, n, int(y.sum()), dies, raons_cost),
        }
    comb, reg = t["alerta_comb"].to_numpy() == 1, t["alerta_regles"].to_numpy() == 1
    resultat["solapament"] = {
        "totes_dues": int(np.logical_and(comb, reg).sum()),
        "encerts_nomes_regles": int(np.logical_and.reduce([reg, ~comb, y == 1]).sum()),
        "encerts_nomes_model": int(np.logical_and.reduce([comb, ~reg, y == 1]).sum()),
    }
    resultat["sense_sistema"] = costos(0, 0, int(y.sum()), dies, raons_cost)
    resultat["latencia"] = latencia(con)
    resultat["injeccio"] = injeccio_resultats(con, e["patrons"])
    etiqueta_alertes(con, ctx)
    return resultat


def paritat(t: pl.DataFrame, man: dict, puntuacions_desades) -> dict:
    from tfm_aml.plataforma.replica import paritat as paritat_models

    r = {
        "e4_s6": t["p_e4"].to_numpy().astype(np.float32),
        "e6": t["p_e6"].to_numpy().astype(np.float32),
        SERVIT: t["z_comb"].to_numpy(),
    }
    desades = {m: np.asarray(puntuacions_desades(m)["prova"]) for m in r}
    sortida = paritat_models(r, desades, man["llindars_k240"])
    try:
        regles_desades = np.asarray(puntuacions_desades("e0")["prova"], np.float32)
        propies = t["punts_regles"].to_numpy().astype(np.float32)
        sortida["regles"] = {
            "correcta": bool(np.array_equal(propies, regles_desades)),
            "diferencia_maxima": float(np.max(np.abs(propies - regles_desades))),
        }
    except FileNotFoundError:
        sortida["regles"] = None
    return sortida


def latencia(con) -> dict:
    lots = pl.read_database("SELECT * FROM lots", con)
    espera = pl.read_database("SELECT espera_s FROM puntuades", con)["espera_s"].to_numpy()
    total = lots["t_total"].to_numpy() * 1000

    def p(v):
        return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}

    return {
        "etapes_ms": {e: p(lots[f"t_{e}"].to_numpy() * 1000) for e in bd.ETAPES},
        "lot_total_ms": {**p(total), "max": float(total.max())},
        "espera_mitjana_s": float(espera.mean()),
        "decisio_p95_s": float(np.percentile(espera, 95) + np.percentile(total, 95) / 1000),
    }


def injeccio_resultats(con, patrons: list) -> dict:
    if not patrons:
        return {}
    files = []
    for pt in patrons:
        r = {**pt}
        for model, col in (("e4", "alerta_e4"), ("e6", "alerta_e6"), ("comb", "alerta_comb")):
            n = con.execute(
                f"SELECT COALESCE(SUM({col}), 0), COUNT(*) FROM puntuades WHERE patro = ?",
                (pt["patro"],),
            ).fetchone()
            r[f"alertes_{model}"], r["puntuades"] = int(n[0]), int(n[1])
            r[f"detectat_{model}"] = int(n[0] > 0)
        for model, nom in (("e4", "e4_s6"), ("comb", SERVIT)):
            raons = raons_alerta_maxima(con, pt["patro"], nom)
            r[f"coherent_{model}"] = int(bool(raons) and ex.coherent(raons))
            if model == "comb":
                principal = [x for x in raons if x["tipus"] != "condicio"]
                r["primera_rao"] = principal[0]["descripcio"] if principal else ""
        con.execute(
            "INSERT INTO patrons VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                r["patro"],
                r["tipologia"],
                r["format"],
                r["repeticio"],
                r["potes"],
                r["inici"],
                r["alertes_e4"],
                r["alertes_e6"],
                r["alertes_comb"],
                r["detectat_e4"],
                r["detectat_e6"],
                r["detectat_comb"],
                r["coherent_e4"],
                r["coherent_comb"],
                r["primera_rao"],
            ),
        )
        files.append(r)
    con.commit()
    return resum_injeccio(files)


def raons_alerta_maxima(con, patro: str, model: str) -> list:
    fila = con.execute(
        "SELECT id_alerta FROM alertes WHERE patro = ? AND model = ? ORDER BY puntuacio DESC "
        "LIMIT 1",
        (patro, model),
    ).fetchone()
    if fila is None:
        return []
    return [
        {"tipus": t, "element": el, "descripcio": d}
        for t, el, d in con.execute(
            "SELECT tipus, element, descripcio FROM raons WHERE id_alerta = ? ORDER BY rang",
            (fila[0],),
        ).fetchall()
    ]


def resum_injeccio(files: list) -> dict:
    sortida = {"patrons": len(files), "per_model": {}, "graella": {}}
    for model in ("e4", "e6", "comb"):
        sortida["per_model"][model] = {
            "detectats": sum(r[f"detectat_{model}"] for r in files),
            "per_format": {
                f: sum(r[f"detectat_{model}"] for r in files if r["format"] == f)
                for f in sorted({r["format"] for r in files})
            },
        }
    for model in ("e4", "comb"):
        sortida["per_model"][model]["coherents"] = sum(r[f"coherent_{model}"] for r in files)
    for r in files:
        g = sortida["graella"].setdefault(
            f"{r['tipologia']} {r['format']}",
            {"n": 0, "potes": 0, **{f"detectats_{m}": 0 for m in ("e4", "e6", "comb")}},
        )
        g["n"] += 1
        g["potes"] += r["potes"]
        for m in ("e4", "e6", "comb"):
            g[f"detectats_{m}"] += r[f"detectat_{m}"]
    sortida["totes_les_potes_puntuades"] = all(r["puntuades"] == r["potes"] for r in files)
    return sortida


def etiqueta_alertes(con, ctx) -> None:
    files = con.execute("SELECT id_alerta, id FROM alertes WHERE patro IS NULL").fetchall()
    con.executemany(
        "UPDATE alertes SET etiqueta = ?, tipologia = ? WHERE id_alerta = ?",
        [
            (
                int(ctx.y[i]),
                ctx.noms_tipologies[int(ctx.tipologia[i])] if ctx.y[i] else "",
                a,
            )
            for a, i in files
        ],
    )
    con.commit()


def veredictes(r: dict) -> dict:
    from tfm_aml.plataforma.especificacio import ESPECIFICACIO_D27

    p = r["paritat"]
    correcta = all(v is None or v["correcta"] for v in p.values())
    return {
        "D27 regla AJ (paritat amb injecció)": "sí" if correcta else "no",
        "D27 regla AK (latència)": (
            "sí"
            if r["latencia"]["decisio_p95_s"] <= ESPECIFICACIO_D27["criteri_latencia_s"]
            else "no"
        ),
    }


# Bucle ràpid


def executa(e: dict) -> dict:
    sistema, con = e["sistema"], e["con"]
    from tfm_aml.variables import microlots

    inici = time.perf_counter()
    bd.desa_valor(con, "fase", "rapida")
    n = 0
    for b, lot in microlots.lots(e["taula"], MINUT):
        sistema.processa(b, lot)
        n += lot.height
    bd.desa_valor(con, "fase", "acabat")
    con.commit()
    return {"files_processades": n, "segons": time.perf_counter() - inici}


def escriu_resum(resum: dict, nom: str) -> None:
    RUTA_INFORMES_PLATAFORMA.mkdir(parents=True, exist_ok=True)
    ruta = RUTA_INFORMES_PLATAFORMA / f"{nom}.json"
    ruta.write_text(json.dumps(resum, indent=2, default=float), encoding="utf-8")
    registre.info(f"Escrit: {ruta}")


def informa(r: dict) -> None:
    registre.info(
        f"Sistema amb lots d'un minut: {r['files_processades']} transaccions en {r['segons']:.0f} s"
    )
    for nom, v in r["models"].items():
        registre.info(
            f"  {nom}: {v['alertes_dia']:.0f} alertes al dia, precisió {v['precisio']:.3f}, "
            f"recall {v['recall']:.3f}, capacitat {v['us_capacitat']:.0%}, cost relatiu "
            f"{v['costos']['r10']['cost_relatiu']:.3f} (r 10) i "
            f"{v['costos']['r100']['cost_relatiu']:.3f} (r 100)"
        )
    registre.info(f"  solapament de comb_s6_e6 i les regles: {r['solapament']}")
    for m, v in r["paritat"].items():
        registre.info(f"  paritat {m}: {v}")
    lat = r["latencia"]
    registre.info(
        "  latència per lot (p95, ms): "
        + "; ".join(f"{k} {v['p95']:.1f}" for k, v in lat["etapes_ms"].items())
        + f"; total {lat['lot_total_ms']['p95']:.1f}; decisió (p95) {lat['decisio_p95_s']:.1f} s"
    )
    inj = r["injeccio"]
    if inj:
        for m, v in inj["per_model"].items():
            registre.info(f"  patrons injectats, {m}: {v}")
        for clau, g in inj["graella"].items():
            registre.info(f"    {clau}: {g}")
    for clau, v in r["veredictes"].items():
        registre.info(f"  {clau}: {v}")


def sistema(arguments: list[str]) -> int:
    """Tasca «bloc10 sistema»."""
    lector = argparse.ArgumentParser(prog="bloc10 sistema")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--sense-injeccio", action="store_true")
    opcions = lector.parse_args(arguments)
    e = prepara(opcions.dispositiu, not opcions.sense_injeccio, RUTA_PAQUET / "sistema.sqlite")
    info = executa(e)
    r = {**info, **avalua(e)}
    r["veredictes"] = veredictes(r)
    bd.desa_valor(e["con"], "avaluacio", json.dumps(r, default=float))
    e["con"].commit()
    informa(r)
    escriu_resum(r, "sistema")
    from tfm_aml.plataforma.quadre import desa_estatic

    desa_estatic(RUTA_PAQUET / "sistema.sqlite", RUTA_INFORMES_PLATAFORMA / "quadre_sistema.html")
    e["con"].close()
    return 0
