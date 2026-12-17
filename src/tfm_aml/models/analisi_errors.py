"""Bloc 8d (D24): anàlisi d'errors dels models de l'escala.

  bloc8 errors   positius sense tipologia, sostre de capacitat, falsos positius, mecanismes del
                 dèficit de l'E6 a BIPARTITE i STACK, recall per format i regles Y i Z de D24

Unitat d'anàlisi: cada positiu de prova dels tres plecs (nucli, sense el tram final). Per a cada
model, llavor i pressupost, el crèdit d'un positiu és 1 si entra a les k alertes del plec, 0 si no,
i la fracció del seu grup d'empat si el tall hi cau dins: la mateixa regla que el recall del
protocol. El crèdit del model és la mitjana de les llavors. El rang d'un positiu és la fracció de
negatius del seu plec amb una puntuació més baixa (els empats compten la meitat), de manera que la
mitjana dels rangs és l'AUC.

Mecanismes (D24). Per a cada positiu amb tipologia, el context és el conjunt d'arestes del mateix
intent que comparteixen un compte amb l'aresta objectiu (veïnatge d'un salt):
  finestra    l'intent hi té arestes anteriors dins de [m - 1440, m), només anteriors a les 24 h,
              només del mateix minut o cap
  truncament  si en té a la finestra: almenys una és entre les 10 arestes d'entrada o de sortida
              més recents del compte que toca (visible al primer salt de l'E6) o cap ho és
  parella     l'origen ja havia enviat al destí en un minut anterior, sense límit de temps

Les etiquetes, la tipologia i els comptes implicats només serveixen per avaluar.
"""

import argparse
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

DECISIO = "D24"
MODELS = ("e4_s6", "e4_gfp_alea", "e5", "e6", "comb_s6_e6", "comb_alea_e6")
MODELS_Y = ("e4_s6", "e6", "comb_s6_e6")
MODELS_TAULA = ("e4_s6", "e6", "comb_s6_e6")
REFERENCIA, GNN = "e4_s6", "e6"
TIPOLOGIES_Z = ("BIPARTITE", "STACK")
PRESSUPOSTOS = (240, 1000)
VEINS = 10
FINESTRA = 1440
MINIM_CASOS = 30
QUOTA_MAJORIA = 0.5
MINIM_FORMAT = 20
REPLIQUES = 1000
LLAVOR_BOOTSTRAP = 20261217
CARPETA = RUTA_INFORMES / "escala" / "errors_8d"
FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
CATEGORIES_FINESTRA = ("a la finestra", "només abans de 24 h", "només al mateix minut", "cap")
ESPECIFICACIO_D24 = {
    "versio": 1,
    "models": list(MODELS),
    "models_regla_y": list(MODELS_Y),
    "referencia_i_gnn": [REFERENCIA, GNN],
    "tipologies_regla_z": list(TIPOLOGIES_Z),
    "pressupostos": list(PRESSUPOSTOS),
    "veins_primer_salt": VEINS,
    "finestra_minuts": FINESTRA,
    "minim_casos_estrat": MINIM_CASOS,
    "quota_majoria": QUOTA_MAJORIA,
    "repliques": REPLIQUES,
    "llavor_bootstrap": LLAVOR_BOOTSTRAP,
    "nivell": 0.95,
    "credit": "regla del protocol amb empats proporcionals, mitjana de les llavors",
    "regla_y": "AUC dels positius sense tipologia contra els negatius del plec, mitjana dels "
    "plecs; bootstrap dels positius dins de cada plec",
    "regla_z": "dèficit e4_s6 menys e6 del crèdit a 240; estrat actiu menys estrat de referència; "
    "bootstrap per intents",
}


def signatura() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D24)


# Crèdit i rang de cada positiu


def credits_plec(s, y, dies: float, pressupostos=PRESSUPOSTOS) -> tuple[dict, np.ndarray]:
    """Crèdit de cada positiu (en l'ordre de np.flatnonzero(y)) per a cada pressupost diari i
    ordre descendent estable de les puntuacions."""
    from tfm_aml.avaluacio.metriques import Puntuacions, n_alertes

    s = np.asarray(s, np.float64)
    p = Puntuacions(s, y)
    ordre = np.argsort(-s, kind="stable")
    pesos = np.ones(p.n)
    acumulat = np.cumsum(pesos)[p.finals]
    lloc = np.searchsorted(np.flatnonzero(np.asarray(y) == 1), ordre[p.positius])
    credits = {}
    for b in pressupostos:
        credit = np.empty(len(lloc))
        credit[lloc] = p.credit_positius(pesos, acumulat, n_alertes(dies, b, p.n))
        credits[b] = credit
    return credits, ordre


def credit_positius(s, y, dies: float, pressupost: float) -> np.ndarray:
    """Crèdit de cada positiu, en l'ordre de np.flatnonzero(y), amb un sol pressupost diari."""
    return credits_plec(s, y, dies, (pressupost,))[0][pressupost]


def rang_positius(s, y) -> np.ndarray:
    """Fracció de negatius per sota de cada positiu (empats a la meitat); la mitjana és l'AUC."""
    s, y = np.asarray(s, np.float64), np.asarray(y)
    negatius = np.sort(s[y == 0])
    positius = s[y == 1]
    baix = np.searchsorted(negatius, positius, side="left")
    alt = np.searchsorted(negatius, positius, side="right")
    return (baix + 0.5 * (alt - baix)) / len(negatius)


def ap_subconjunt(s, y, mascara_positius, pi_ref: float) -> float:
    """AP estandarditzada amb tots els negatius i només els positius marcats."""
    from tfm_aml.avaluacio.metriques import Puntuacions

    y = np.asarray(y)
    files = np.logical_or(y == 0, np.logical_and(y == 1, mascara_positius))
    if not np.any(y[files] == 1):
        return float("nan")
    return Puntuacions(np.asarray(s)[files], y[files]).estadistics(pi_ref=pi_ref)["ap_std"]


def falsos_positius(ordre, y, dies: float, implicats) -> tuple[int, int, int]:
    """Alertes a 240 al dia, falsos positius i falsos positius que toquen un compte implicat."""
    from tfm_aml.avaluacio.metriques import n_alertes

    alertes = ordre[: int(n_alertes(dies, 240, len(ordre)))]
    falsos = alertes[np.asarray(y)[alertes] == 0]
    return len(alertes), len(falsos), int(np.asarray(implicats)[falsos].sum())


# Dades de prova


@dataclass
class Prova:
    ctx: Any
    plecs: list
    pi_ref: float
    taula: pl.DataFrame
    origen: np.ndarray
    desti: np.ndarray
    minut: np.ndarray
    index: np.ndarray
    plec: np.ndarray
    implicats: np.ndarray
    implicats_tipologia: np.ndarray


COLUMNES = [
    "id_transaccio",
    "timestamp",
    "compte_origen",
    "compte_desti",
    "payment_format",
    "import_pagat_usd",
    "moneda_diferent",
    "mateix_banc",
    "autobucle",
]


def codis_comptes(taula: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    noms = pl.concat([taula["compte_origen"], taula["compte_desti"]]).unique().sort()
    codis = dict(zip(noms.to_list(), range(len(noms)), strict=True))
    origen = taula["compte_origen"].replace_strict(codis).to_numpy().astype(np.int64)
    return origen, taula["compte_desti"].replace_strict(codis).to_numpy().astype(np.int64)


def toca(origen, desti, files) -> np.ndarray:
    """Files que comparteixen algun compte amb les files donades."""
    comptes = np.union1d(origen[files], desti[files])
    return np.logical_or(np.isin(origen, comptes), np.isin(desti, comptes))


def carrega_prova() -> Prova:
    from tfm_aml.eda.comu import carrega_taula
    from tfm_aml.models.paritat import context_prova

    ctx, plecs, pi_ref = context_prova()
    taula = carrega_taula().select(COLUMNES).sort("id_transaccio")
    if taula.height != len(ctx.y):
        raise SystemExit("La taula d'anàlisi no té les mateixes files que el context.")
    minut = ((taula["timestamp"] - ctx.inici).dt.total_seconds() // 60).to_numpy()
    if not np.allclose(minut, np.floor(ctx.hores * 60 + 1e-6)):
        raise SystemExit("Els minuts de la taula no coincideixen amb les hores del context.")
    origen, desti = codis_comptes(taula)
    index = np.concatenate([p.prova[ctx.y[p.prova] == 1] for p in plecs])
    plec = np.concatenate([np.full(int(ctx.y[p.prova].sum()), i) for i, p in enumerate(plecs)])
    positius = np.flatnonzero(ctx.y == 1)
    amb = positius[ctx.amb_intent[positius]]
    return Prova(
        ctx,
        plecs,
        pi_ref,
        taula,
        origen,
        desti,
        minut.astype(np.int64),
        index,
        plec,
        toca(origen, desti, positius),
        toca(origen, desti, amb),
    )


# Resultats per model


@dataclass
class Resultat:
    llavors: list = field(default_factory=list)
    credit: dict = field(default_factory=dict)
    rang: Any = None
    auc_plec: Any = None
    ap: dict = field(default_factory=dict)
    alertes: Any = None


def puntuacions_model(model: str, plecs) -> dict[int, list[np.ndarray]]:
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA

    arrel = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model
    llavors = sorted(int(f.stem.split("_s")[1]) for f in arrel.glob(f"{plecs[0].nom}_s*.npz"))
    if not llavors:
        raise SystemExit(f"No hi ha puntuacions de {model} a {arrel}.")
    return {s: [np.load(arrel / f"{p.nom}_s{s}.npz")["prova"] for p in plecs] for s in llavors}


def avalua_llavor(d: Prova, vectors: list[np.ndarray]) -> dict:
    ctx = d.ctx
    credit = {b: [] for b in PRESSUPOSTOS}
    rang, ap, alertes = [], {"tot": [], "amb": [], "sense": []}, np.zeros(3)
    for plec, s in zip(d.plecs, vectors, strict=True):
        y, amb = ctx.y[plec.prova], ctx.amb_intent[plec.prova]
        if len(s) != len(y):
            raise SystemExit(f"{plec.nom}: la mida de les puntuacions no és la del protocol.")
        credits, ordre = credits_plec(s, y, plec.dies_prova)
        for b in PRESSUPOSTOS:
            credit[b].append(credits[b])
        rang.append(rang_positius(s, y))
        ap["tot"].append(ap_subconjunt(s, y, np.ones(len(y), bool), d.pi_ref))
        ap["amb"].append(ap_subconjunt(s, y, amb, d.pi_ref))
        ap["sense"].append(ap_subconjunt(s, y, ~amb, d.pi_ref))
        alertes += falsos_positius(ordre, y, plec.dies_prova, d.implicats[plec.prova])
    return {
        "credit": {b: np.concatenate(v) for b, v in credit.items()},
        "rang": np.concatenate(rang),
        "ap": {k: float(np.mean(v)) for k, v in ap.items()},
        "alertes": alertes,
    }


def avalua_model(d: Prova, model: str) -> Resultat:
    r = Resultat()
    llavors = puntuacions_model(model, d.plecs)
    parcials = []
    for llavor, vectors in llavors.items():
        parcials.append(avalua_llavor(d, vectors))
        r.llavors.append(llavor)
    r.credit = {b: np.mean([p["credit"][b] for p in parcials], axis=0) for b in PRESSUPOSTOS}
    r.rang = np.mean([p["rang"] for p in parcials], axis=0)
    r.ap = {k: float(np.mean([p["ap"][k] for p in parcials])) for k in ("tot", "amb", "sense")}
    r.alertes = np.sum([p["alertes"] for p in parcials], axis=0)
    return r


# Mecanismes del dèficit (context de l'intent)


def ordenacio_nodes(node, minut, escala: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordre estable per (node, minut, fila), clau ordenada i posició de cada aresta en l'ordre."""
    clau = node * escala + minut
    ordre = np.argsort(clau, kind="stable")
    posicio = np.empty(len(ordre), np.int64)
    posicio[ordre] = np.arange(len(ordre))
    return ordre, clau[ordre], posicio


class Veinatge:
    """Rang de recència d'una aresta a la llista d'entrada o de sortida d'un compte abans d'un tall
    (0 és la més recent), amb la mateixa ordenació que el graf temporal de les GNN."""

    def __init__(self, origen, desti, minut):
        self.escala = int(minut.max()) + 2
        self.origen, self.desti, self.minut = origen, desti, minut
        _, self.clau_e, self.pos_e = ordenacio_nodes(desti, minut, self.escala)
        _, self.clau_s, self.pos_s = ordenacio_nodes(origen, minut, self.escala)

    def rang(self, aresta: int, node: int, tall: int, entrada: bool) -> int:
        clau, pos = (self.clau_e, self.pos_e) if entrada else (self.clau_s, self.pos_s)
        alt = int(np.searchsorted(clau, node * self.escala + tall, side="left"))
        return alt - 1 - int(pos[aresta])

    def visible(self, aresta: int, nodes, tall: int, k: int = VEINS) -> bool:
        """L'aresta és entre les k més recents d'entrada o de sortida d'algun dels nodes."""
        for node in nodes:
            if self.desti[aresta] == node and self.rang(aresta, node, tall, True) < k:
                return True
            if self.origen[aresta] == node and self.rang(aresta, node, tall, False) < k:
                return True
        return False


def files_intent(intent: np.ndarray) -> dict[int, np.ndarray]:
    files = np.flatnonzero(intent >= 0)
    ordre = files[np.argsort(intent[files], kind="stable")]
    claus, inicis = np.unique(intent[ordre], return_index=True)
    return dict(zip(claus.tolist(), np.split(ordre, inicis[1:]), strict=True))


def context_positiu(v: Veinatge, i: int, intent_files: np.ndarray) -> tuple[str, str]:
    """Categoria de finestra i de truncament del positiu i (truncament buit si no n'hi ha)."""
    nodes = (int(v.origen[i]), int(v.desti[i]))
    m = int(v.minut[i])
    altres = intent_files[intent_files != i]
    comparteix = np.logical_or(np.isin(v.origen[altres], nodes), np.isin(v.desti[altres], nodes))
    context = altres[comparteix]
    anteriors = context[v.minut[context] < m]
    finestra = anteriors[v.minut[anteriors] >= m - FINESTRA]
    if len(finestra):
        visibles = any(v.visible(int(j), nodes, m) for j in finestra)
        return CATEGORIES_FINESTRA[0], "visible" if visibles else "truncat"
    if len(anteriors):
        return CATEGORIES_FINESTRA[1], ""
    if np.any(v.minut[context] == m):
        return CATEGORIES_FINESTRA[2], ""
    return CATEGORIES_FINESTRA[3], ""


def parella_repetida(origen, desti, minut, files) -> np.ndarray:
    """Per a cada fila donada, si la mateixa parella té alguna transacció en un minut anterior."""
    n_nodes = int(max(origen.max(), desti.max())) + 1
    escala = int(minut.max()) + 2
    parella = origen * n_nodes + desti
    clau = np.sort(parella * escala + minut)
    abans = np.searchsorted(clau, parella[files] * escala + minut[files], side="left")
    inici = np.searchsorted(clau, parella[files] * escala, side="left")
    return abans > inici


def durada_intents(d: Prova) -> dict[int, float]:
    """Hores entre la primera i l'última transacció de cada intent."""
    ctx = d.ctx
    files = np.flatnonzero(ctx.amb_intent)
    t = pl.DataFrame({"intent": ctx.intent[files], "h": ctx.hores[files]})
    t = t.group_by("intent").agg((pl.col("h").max() - pl.col("h").min()).alias("durada"))
    return dict(zip(t["intent"].to_list(), t["durada"].to_list(), strict=True))


def mecanismes(d: Prova) -> pl.DataFrame:
    """Una fila per positiu de prova amb les categories de context i de la parella."""
    ctx = d.ctx
    v = Veinatge(d.origen, d.desti, d.minut)
    per_intent = files_intent(ctx.intent)
    durada = durada_intents(d)
    finestra, truncament, durades = [], [], []
    for i in d.index:
        if not ctx.amb_intent[i]:
            finestra.append("")
            truncament.append("")
            durades.append(float("nan"))
            continue
        f, t = context_positiu(v, int(i), per_intent[int(ctx.intent[i])])
        finestra.append(f)
        truncament.append(t)
        durades.append(durada[int(ctx.intent[i])])
    return pl.DataFrame(
        {
            "fila": d.index,
            "finestra": finestra,
            "truncament": truncament,
            "parella_repetida": parella_repetida(d.origen, d.desti, d.minut, d.index),
            "durada_intent_h": durades,
        }
    )


# Bootstrap


def bootstrap_estrats(deficit, intent, actiu, referencia, repliques=REPLIQUES):
    """Diferència de mitjanes del dèficit (estrat actiu menys referència), remostrejant intents."""
    unics, grup = np.unique(intent, return_inverse=True)
    generador = np.random.default_rng(LLAVOR_BOOTSTRAP)
    valors = np.empty(repliques)
    for r in range(repliques):
        pesos = np.bincount(generador.integers(0, len(unics), len(unics)), minlength=len(unics))
        w = pesos[grup].astype(float)
        wa, wr = w * actiu, w * referencia
        if wa.sum() == 0 or wr.sum() == 0:
            valors[r] = np.nan
            continue
        valors[r] = (wa * deficit).sum() / wa.sum() - (wr * deficit).sum() / wr.sum()
    return np.nanquantile(valors, [0.025, 0.975])


def bootstrap_auc(rangs_per_plec: list[np.ndarray], repliques=REPLIQUES) -> np.ndarray:
    generador = np.random.default_rng(LLAVOR_BOOTSTRAP)
    valors = np.zeros(repliques)
    for rangs in rangs_per_plec:
        mostres = generador.integers(0, len(rangs), (repliques, len(rangs)))
        valors += rangs[mostres].mean(axis=1)
    return np.quantile(valors / len(rangs_per_plec), [0.025, 0.975])


# Regles


def veredicte_z(n_actiu: int, n_ref: int, interval, quota: float) -> str:
    if min(n_actiu, n_ref) < MINIM_CASOS:
        return "massa pocs casos"
    if interval[0] > 0:
        return "explica la majoria" if quota >= QUOTA_MAJORIA else "contribueix"
    if interval[1] < 0:
        return "va en sentit contrari"
    return "no contribueix"


def estrats_z(t: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    f, tr = t["finestra"].to_numpy(), t["truncament"].to_numpy()
    p = t["parella_repetida"].to_numpy()
    a_finestra = f == CATEGORIES_FINESTRA[0]
    return {
        "finestra": (
            f == CATEGORIES_FINESTRA[1],
            a_finestra,
            "només abans de 24 h contra a la finestra",
        ),
        "truncament": (
            np.logical_and(a_finestra, tr == "truncat"),
            np.logical_and(a_finestra, tr == "visible"),
            "truncat contra visible (positius amb context a la finestra)",
        ),
        "parella": (p, ~p, "parella repetida contra parella nova"),
    }


def regla_z(t: pl.DataFrame, informe) -> dict:
    """t: positius de BIPARTITE i STACK amb el crèdit de la referència i de la GNN."""
    deficit = (t[f"credit240_{REFERENCIA}"] - t[f"credit240_{GNN}"]).to_numpy()
    intent = t["intent"].to_numpy()
    total = deficit.sum()
    resultats = {}
    informe(
        f"  Població: {len(t)} positius de {' i '.join(TIPOLOGIES_Z)}, dèficit mitjà "
        f"{deficit.mean():+.4f} (crèdit d'{REFERENCIA} menys el de l'{GNN} a 240 al dia)"
    )
    for nom, (actiu, ref, text) in estrats_z(t).items():
        n_a, n_r = int(actiu.sum()), int(ref.sum())
        if min(n_a, n_r) == 0:
            dif, interval, quota = float("nan"), (float("nan"), float("nan")), float("nan")
        else:
            dif = deficit[actiu].mean() - deficit[ref].mean()
            interval = bootstrap_estrats(deficit, intent, actiu, ref)
            quota = deficit[actiu].sum() / total if total > 0 else float("nan")
        veredicte = veredicte_z(n_a, n_r, interval, quota)
        informe(
            f"  regla Z ({nom}: {text}): {n_a} i {n_r} positius, dèficit "
            f"{deficit[actiu].mean() if n_a else float('nan'):+.4f} i "
            f"{deficit[ref].mean() if n_r else float('nan'):+.4f}, diferència {dif:+.4f} "
            f"[{interval[0]:+.4f}, {interval[1]:+.4f}], quota del dèficit total {quota:.2f}: "
            f"{veredicte}"
        )
        resultats[f"D24 regla Z {nom}"] = veredicte
    return resultats


def regla_y(d: Prova, resultats: dict, informe) -> dict:
    sense = ~d.ctx.amb_intent[d.index]
    sortida = {}
    for model in MODELS_Y:
        if model not in resultats:
            continue
        rangs = [
            resultats[model].rang[np.logical_and(d.plec == i, sense)] for i in range(len(d.plecs))
        ]
        auc = float(np.mean([r.mean() for r in rangs]))
        baix, alt = bootstrap_auc(rangs)
        text = "per sobre de l'atzar" if baix > 0.5 else "no es distingeix de l'atzar"
        if alt < 0.5:
            text = "per sota de l'atzar"
        informe(
            f"  regla Y ({model}): AUC dels positius sense tipologia {auc:.4f} [{baix:.4f}, "
            f"{alt:.4f}]: {text}"
        )
        sortida[f"D24 regla Y {model}"] = "sí" if baix > 0.5 else "no"
    return sortida


# Seccions de l'informe


def recall(credit: np.ndarray, mascara) -> float:
    return float(credit[mascara].mean()) if np.any(mascara) else float("nan")


def seccio_sense_tipologia(d: Prova, resultats: dict, informe) -> None:
    amb = d.ctx.amb_intent[d.index]
    informe("")
    informe("A. Positius sense tipologia (no són a cap intent del fitxer de patrons)")
    informe(
        f"  Positius de prova: {len(amb)}, amb tipologia {int(amb.sum())}, sense "
        f"{int((~amb).sum())}"
    )
    for model, r in resultats.items():
        auc_amb, auc_sense = r.rang[amb].mean(), r.rang[~amb].mean()
        informe(
            f"  {model} ({len(r.llavors)} llavors): recall a 240 amb "
            f"{recall(r.credit[240], amb):.3f} i sense {recall(r.credit[240], ~amb):.3f}; a 1000 "
            f"amb {recall(r.credit[1000], amb):.3f} i sense {recall(r.credit[1000], ~amb):.3f}; "
            f"AUC amb {auc_amb:.4f} i sense {auc_sense:.4f}; AP estandarditzada "
            f"{r.ap['tot']:.4f}, només amb tipologia {r.ap['amb']:.4f}, només sense "
            f"{r.ap['sense']:.4f}"
        )


def descripcio_grup(t: pl.DataFrame, implicats: np.ndarray) -> str:
    n = t.height
    formats = t["payment_format"].value_counts()
    quota = dict(zip(formats["payment_format"].to_list(), formats["count"].to_list(), strict=True))
    text_formats = ", ".join(f"{f} {quota.get(f, 0) / n:.1%}" for f in FORMATS)
    return (
        f"{n} files; {text_formats}; import mediana {t['import_pagat_usd'].median():.0f} USD; "
        f"moneda diferent {t['moneda_diferent'].mean():.1%}; mateix banc "
        f"{t['mateix_banc'].mean():.1%}; autobucle {t['autobucle'].mean():.1%}; toca un compte "
        f"d'un positiu amb tipologia {implicats.mean():.1%}"
    )


def seccio_caracteritzacio(d: Prova, informe) -> None:
    ctx = d.ctx
    prova = np.concatenate([p.prova for p in d.plecs])
    negatius = prova[ctx.y[prova] == 0]
    amb = d.index[ctx.amb_intent[d.index]]
    sense = d.index[~ctx.amb_intent[d.index]]
    informe("  Descripció dels grups de prova (només per avaluar):")
    for nom, files in (("negatius", negatius), ("amb tipologia", amb), ("sense tipologia", sense)):
        informe(f"    {nom}: {descripcio_grup(d.taula[files], d.implicats_tipologia[files])}")


def seccio_sostre(d: Prova, resultats: dict, informe) -> None:
    from tfm_aml.avaluacio.metriques import n_alertes

    ctx = d.ctx
    informe("")
    informe("B. Sostre de capacitat a 240 alertes al dia i falsos positius")
    comb = resultats.get("comb_s6_e6")
    for i, plec in enumerate(d.plecs):
        y = ctx.y[plec.prova]
        k = n_alertes(plec.dies_prova, 240, len(y))
        positius = int(y.sum())
        mascara = d.plec == i
        amb = int(ctx.amb_intent[d.index[mascara]].sum())
        linia = (
            f"  {plec.nom}: k {k:.0f}, positius {positius} ({amb} amb tipologia), k/P "
            f"{k / positius:.3f}"
        )
        if comb is not None:
            sense = ~ctx.amb_intent[d.index]
            r_sense = recall(comb.credit[240], np.logical_and(mascara, sense))
            efectiu = min(k, amb + r_sense * (positius - amb)) / positius
            linia += (
                f"; recall de comb_s6_e6 {recall(comb.credit[240], mascara):.3f}; sostre si es "
                f"detectessin tots els positius amb tipologia {efectiu:.3f}"
            )
        informe(linia)
    prova = np.concatenate([p.prova for p in d.plecs])
    base = d.implicats[prova][ctx.y[prova] == 0].mean()
    informe(f"  Negatius de prova que toquen un compte implicat en algun positiu: {base:.2%}")
    for model, r in resultats.items():
        alertes, falsos, implicats = r.alertes
        quota = implicats / falsos if falsos else float("nan")
        informe(
            f"  {model}: {falsos / alertes:.1%} de falsos positius entre les alertes; d'aquests, "
            f"{quota:.1%} toquen un compte implicat ({quota / base:.1f} vegades la base)"
        )


def taula_positius(d: Prova, resultats: dict, mec: pl.DataFrame) -> pl.DataFrame:
    ctx = d.ctx
    t = mec.with_columns(
        pl.Series("id_transaccio", d.taula["id_transaccio"].to_numpy()[d.index]),
        pl.Series("plec", [d.plecs[i].nom for i in d.plec]),
        pl.Series("intent", ctx.intent[d.index]),
        pl.Series("tipologia", [ctx.noms_tipologies[c] for c in ctx.tipologia[d.index]]),
        pl.Series("format", d.taula["payment_format"].to_numpy()[d.index]),
    )
    for model, r in resultats.items():
        t = t.with_columns(
            pl.Series(f"credit240_{model}", r.credit[240]),
            pl.Series(f"credit1000_{model}", r.credit[1000]),
            pl.Series(f"rang_{model}", r.rang),
        )
    return t


def linia_recalls(t: pl.DataFrame, models) -> str:
    return ", ".join(f"{m} {t[f'credit240_{m}'].mean():.3f}" for m in models)


def seccio_mecanismes(t: pl.DataFrame, informe) -> dict:
    informe("")
    informe(
        "C. Context de l'intent per tipologia (recall a 240 al dia de cada estrat; durada de "
        "l'intent en hores)"
    )
    models = [m for m in MODELS_TAULA if f"credit240_{m}" in t.columns]
    for tip in sorted(set(t["tipologia"].to_list()) - {"sense_tipologia"}):
        sub = t.filter(pl.col("tipologia") == tip)
        durada = sub["durada_intent_h"]
        informe(
            f"  {tip}: {sub.height} positius, durada mediana {durada.median():.1f} h, intents de "
            f"més de 24 h {(durada > 24).mean():.1%}; {linia_recalls(sub, models)}"
        )
        for nom, filtre in (
            *((f"finestra {c}", pl.col("finestra") == c) for c in CATEGORIES_FINESTRA),
            *((f"truncament {c}", pl.col("truncament") == c) for c in ("visible", "truncat")),
            ("parella repetida", pl.col("parella_repetida")),
            ("parella nova", ~pl.col("parella_repetida")),
        ):
            estrat = sub.filter(filtre)
            if estrat.height:
                informe(f"    {nom}: {estrat.height}; {linia_recalls(estrat, models)}")
    informe("")
    informe(f"Regla Z de D24 ({' i '.join(TIPOLOGIES_Z)} junts):")
    return regla_z(t.filter(pl.col("tipologia").is_in(list(TIPOLOGIES_Z))), informe)


def seccio_formats(t: pl.DataFrame, informe) -> None:
    informe("")
    informe(
        f"D. Recall a 240 al dia per format de pagament (cel·les amb {MINIM_FORMAT} positius o més)"
    )
    models = [m for m in MODELS_TAULA if f"credit240_{m}" in t.columns]
    for f in FORMATS:
        sub = t.filter(pl.col("format") == f)
        if sub.height:
            informe(f"  {f} (tots): {sub.height} positius; {linia_recalls(sub, models)}")
    for tip in sorted(set(t["tipologia"].to_list())):
        for f in FORMATS:
            sub = t.filter((pl.col("tipologia") == tip) & (pl.col("format") == f))
            if sub.height >= MINIM_FORMAT:
                informe(f"  {tip}, {f}: {sub.height} positius; {linia_recalls(sub, models)}")


# Tasca


def errors(arguments: list[str]) -> int:
    """Tasca «bloc8 errors»."""
    lector = argparse.ArgumentParser(prog="bloc8 errors")
    lector.add_argument("--models", nargs="+", default=list(MODELS))
    opcions = lector.parse_args(arguments)
    from tfm_aml.avaluacio.informe_protocol import Informe
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    inici = time.perf_counter()
    d = carrega_prova()
    resultats = {}
    for model in opcions.models:
        resultats[model] = avalua_model(d, model)
        registre.info(f"{model}: {len(resultats[model].llavors)} llavors avaluades")
    mec = mecanismes(d)
    t = taula_positius(d, resultats, mec)
    informe = Informe()
    informe(f"Anàlisi d'errors de D24 (signatura {signatura()[:12]})")
    seccio_sense_tipologia(d, resultats, informe)
    seccio_caracteritzacio(d, informe)
    informe("")
    informe("Regla Y de D24:")
    regla_y(d, resultats, informe)
    seccio_sostre(d, resultats, informe)
    seccio_mecanismes(t, informe)
    seccio_formats(t, informe)
    CARPETA.mkdir(parents=True, exist_ok=True)
    t.write_csv(CARPETA / "positius.csv")
    (CARPETA / "errors.txt").write_text("\n".join(informe.linies) + "\n", encoding="utf-8")
    segons = time.perf_counter() - inici
    registre.info(f"Escrit: {CARPETA} (errors.txt i positius.csv), {segons:.0f} s")
    return 0
