"""Bloc 9 (D25): explicabilitat amb un protocol comú per a arbres i GNN (G4).

  bloc9 explica   explicació i proves de pertorbació de les alertes de prova (llavor 0)
                  d'e4_s6, e4_gfp_alea, l'E5, l'E6 i comb_s6_e6
  bloc9 informe   regles AC i AD i descriptius AE i AF de D25

Alertes: les 240 al dia de cada plec de prova (400 per plec), segons el logit exacte de cada model a
la llavor 0: el marge a l'XGBoost, la sortida abans de la sigmoide a les GNN i, a comb_s6_e6, la
mitjana dels dos logits estandarditzats amb la validació (D23).

Elements d'una explicació. Les 10 variables del grup 1 (els atributs de la transacció avaluada)
són comunes a tots els models. Als arbres, la resta d'elements són les altres variables (40 a e4_s6
i 92 a e4_gfp_alea) i la importància és el valor TreeSHAP (Lundberg et al., 2020). A les GNN, la
resta d'elements són les transaccions de context de l'arbre de càlcul (dos salts) i la importància
és l'oclusió (Zeiler i Fergus, 2014): la caiguda del logit quan l'element es treu sol. A
comb_s6_e6, la importància és la de cada component dividida pel doble de la seva desviació de
validació, i en una variable del grup 1 se sumen les dels dos components.

Treure un element: una variable pren el valor de referència del plec (la mediana d'una mostra de
l'entrenament; la moda en el format i la moneda); una aresta surt de l'arbre (es posa a zero la
màscara de totes les seves aparicions, i els graus dels nodes no canvien).

  Fidelitat (AC): caiguda del logit, en desviacions de validació del model, quan es treuen junts
      els k elements més importants, menys la mitjana de 20 conjunts aleatoris de k elements de la
      mateixa alerta. Una alerta sobreviu si continua per sobre del logit de l'alerta 400 del plec.
  Coincidència (AD): dels 5 elements de context més importants (arestes), la fracció que pertany a
      l'intent documentat de l'alerta, menys la fracció d'arestes de l'intent dins de l'arbre, que
      és l'esperança d'una tria a l'atzar (Shahbazi et al.). També amb els comptes: arestes amb els
      dos comptes dins dels comptes de l'intent.
  Contrafactual ACH (AE): la transacció alertada passa d'ACH a Cheque, el format més freqüent dels
      negatius, i es mira si continua sent una alerta.
  Quotes (AF): part de la suma dels valors absoluts de la importància de cada família.

Les etiquetes, les tipologies i els intents només serveixen per avaluar.
"""

import argparse
import json
import time
from typing import Optional

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_INFORMES

registre = missatges.obte(__name__)

DECISIO = "D25"
MODELS = ("e4_s6", "e4_gfp_alea", "e5", "e6", "comb_s6_e6")
ARBRES = {"e4_s6": None, "e4_gfp_alea": "gfp_alea"}
GNN = ("e5", "e6")
COMBINACIO = {"comb_s6_e6": ("e4_s6", "e6")}
MODELS_AD = ("e5", "e6")
MINIM_AD = 30
KS = (1, 3, 5, 10)
K_REGLA = 5
ATZAR = 20
ALERTES_DIA = 240
MOSTRA_REFERENCIA = 200_000
LLAVOR = 20261218
REPLIQUES = 1000
PRINCIPALS = 10
LOT_REPLIQUES = 512
FORMAT_ORIGINAL, FORMAT_CONTRAFACTUAL = "ACH", "Cheque"
CATEGORIQUES_ARBRE = ("g1_format", "g1_moneda_pagada")
PREFIX_ARESTA = "aresta:"
FAMILIES = {
    "G1 transacció": "g1",
    "G2 finestres": "g2_finestres",
    "G2 historial": "g2_historial",
    "G3 parell": "g3_parell",
    "G3 estructura": "g3_estructura",
    "GFP": "gfp",
    "Context": "context",
}
CARPETA = RUTA_INFORMES / "explicabilitat" / "d25"
ESPECIFICACIO_D25 = {
    "versio": 1,
    "models": list(MODELS),
    "llavor_models": 0,
    "alertes_dia": ALERTES_DIA,
    "ks": list(KS),
    "k_regla": K_REGLA,
    "conjunts_aleatoris": ATZAR,
    "mostra_referencia": MOSTRA_REFERENCIA,
    "llavor": LLAVOR,
    "repliques": REPLIQUES,
    "nivell": 0.95,
    "importancia": {
        "arbres": "TreeSHAP (pred_contribs) a l'escala del marge",
        "gnn": "oclusió d'un element: logit complet menys logit sense l'element",
        "combinacio": "importància de cada component dividida pel doble de la seva desviació de "
        "validació; el grup 1 suma tots dos",
    },
    "treure": "variables al valor de referència del plec (mediana; moda per al format i la "
    "moneda); arestes fora de l'arbre amb la màscara a zero",
    "contrafactual": [FORMAT_ORIGINAL, FORMAT_CONTRAFACTUAL],
    "regla_ac": "caiguda dels k més importants menys la mitjana de 20 conjunts aleatoris, a k = 5; "
    "bootstrap per intents (positius amb tipologia) o per alertes",
    "regla_ad": "precisió de les 5 arestes més importants dins de l'intent menys la fracció de "
    "l'intent a l'arbre; positius amb tipologia alertats amb alguna aresta de l'intent a l'arbre; "
    "E5 i E6; com a mínim 30 alertes",
}


def signatura() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D25)


def noms_grup1() -> list[str]:
    from tfm_aml.models.logistica import BINARIES, CATEGORIQUES, NUMERIQUES

    return [*NUMERIQUES, *BINARIES, *CATEGORIQUES]


def codi_format(nom: str) -> int:
    from tfm_aml.variables.minimes import ORDRE_FORMATS

    return ORDRE_FORMATS.index(nom)


def es_aresta(nom: str) -> bool:
    return nom.startswith(PREFIX_ARESTA)


def familia_element(nom: str, families_arbre: Optional[dict] = None) -> str:
    if es_aresta(nom):
        return "Context"
    if nom in noms_grup1():
        return "G1 transacció"
    if nom.startswith(("gfp_", "gfpi_", "gfpa_")):
        return "GFP"
    return (families_arbre or {}).get(nom, "Context")


def logit_probabilitat(p) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def estandard_validacio(model: str, plec: str) -> tuple[float, float]:
    """Mitjana i desviació del logit de les puntuacions de validació desades (llavor 0)."""
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA

    v = np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model / f"{plec}_s0.npz")["validacio"]
    if model in COMBINACIO:
        v = np.asarray(v, np.float64)
        return float(v.mean()), float(max(v.std(), 1e-12))
    lv = logit_probabilitat(v)
    return float(lv.mean()), float(max(lv.std(), 1e-12))


# Avaluadors: cada model sap preparar una alerta, dir-ne els elements, la importància de cada un i
# el logit quan se'n treuen conjunts


class Arbre:
    """XGBoost reconstruït (explicabilitat.reconstrueix) sobre la seva matriu de variables."""

    def __init__(self, nom, booster, arbres, x, noms, referencia, mitjana, desviacio):
        self.nom, self.booster, self.arbres = nom, booster, arbres
        self.x, self.noms = x, list(noms)
        self.columna = {n: j for j, n in enumerate(self.noms)}
        self.referencia = referencia
        self.mitjana, self.desviacio = mitjana, desviacio
        self.phi: dict[int, np.ndarray] = {}

    def logit_files(self, files: np.ndarray) -> np.ndarray:
        from tfm_aml.models.explicabilitat import marges

        return marges(self.booster, self.x[files], self.arbres)

    def calcula_importancies(self, files: np.ndarray) -> None:
        from tfm_aml.models.explicabilitat import contribucions

        phi, _ = contribucions(self.booster, self.x[files], self.arbres)
        self.phi = {int(f): phi[i] for i, f in enumerate(files)}

    def prepara(self, fila: int) -> dict:
        return {"fila": fila, "x": self.x[fila].astype(np.float32)}

    def elements(self, e: dict) -> list[str]:
        return self.noms

    def importancies(self, e: dict) -> np.ndarray:
        return self.phi[e["fila"]]

    def logits(self, e: dict, conjunts: list, contrafactual: list) -> np.ndarray:
        from tfm_aml.models.explicabilitat import marges

        files = np.repeat(e["x"][None, :], len(conjunts), axis=0)
        for r, conjunt in enumerate(conjunts):
            columnes = [self.columna[n] for n in conjunt if n in self.columna]
            files[r, columnes] = self.referencia[columnes]
            if contrafactual[r]:
                files[r, self.columna["g1_format"]] = codi_format(FORMAT_CONTRAFACTUAL)
        return marges(self.booster, files, self.arbres)


def referencia_arbre(x: np.ndarray, noms, entrenament: np.ndarray) -> np.ndarray:
    """Mediana de cada variable en una mostra de l'entrenament; moda en les categòriques."""
    generador = np.random.default_rng(LLAVOR)
    mostra = np.sort(generador.choice(entrenament, min(MOSTRA_REFERENCIA, len(entrenament)), False))
    xm = x[mostra].astype(np.float64)
    referencia = np.nanmedian(xm, axis=0)
    for nom in CATEGORIQUES_ARBRE:
        if nom in noms:
            c = xm[:, list(noms).index(nom)]
            valors, comptes = np.unique(c[~np.isnan(c)], return_counts=True)
            referencia[list(noms).index(nom)] = valors[np.argmax(comptes)]
    return np.nan_to_num(referencia).astype(np.float32)


def mapa_grup1(x: np.ndarray, noms, entrenament: np.ndarray) -> dict:
    """Columnes de cada variable del grup 1 dins dels atributs de les GNN (mateix ordre que
    e5.atributs_arestes) i, per a les categòriques, els valors de cada indicador."""
    from tfm_aml.models.logistica import BINARIES, CATEGORIQUES, NUMERIQUES

    mapa, posicio = {}, 0
    for nom in (*NUMERIQUES, *BINARIES):
        mapa[nom] = {"columnes": [posicio], "valors": None}
        posicio += 1
    for nom in CATEGORIQUES:
        c = np.nan_to_num(x[entrenament, list(noms).index(nom)], nan=-1).astype(np.int64)
        valors = np.unique(c)
        mapa[nom] = {"columnes": list(range(posicio, posicio + len(valors))), "valors": valors}
        posicio += len(valors)
    return mapa


def referencia_grup1(xa_mostra: np.ndarray, mapa: dict) -> dict:
    """Valor de referència de cada variable a l'espai dels atributs: la mediana de la mostra o
    l'indicador de la categoria més freqüent."""
    referencia = {}
    for nom, m in mapa.items():
        bloc = xa_mostra[:, m["columnes"]]
        if m["valors"] is None:
            referencia[nom] = np.median(bloc, axis=0).astype(np.float32)
        else:
            u = np.zeros(len(m["columnes"]), np.float32)
            u[int(np.argmax(bloc.mean(axis=0)))] = 1.0
            referencia[nom] = u
    return referencia


def indicador_format(mapa: dict, nom_format: str) -> np.ndarray:
    m = mapa["g1_format"]
    posicio = np.flatnonzero(m["valors"] == codi_format(nom_format))
    if not len(posicio):
        raise SystemExit(f"El format {nom_format} no apareix a l'entrenament del plec.")
    u = np.zeros(len(m["columnes"]), np.float32)
    u[int(posicio[0])] = 1.0
    return u


def arestes_arbre(model: str, g, objectius, conf):
    """Índexs de les arestes del primer i del segon salt de l'arbre de càlcul, amb les mateixes
    posicions que les màscares m1 i m2 dels lots de l'E5 (gnn.lot) i de l'E6 (gnn_multi.lot_multi);
    -1 on no hi ha aresta."""
    import torch

    from tfm_aml.models.gnn_multi import veins_dos_sentits
    from tfm_aml.models.graf_temporal import veins_entrada

    k1, k2 = conf.veins
    m = g.minut[objectius]
    arrels = torch.cat([g.origen[objectius], g.desti[objectius]])
    talls = torch.cat([m, m])
    if model == "e5":
        e1, _ = veins_entrada(g, arrels, talls, k1, conf.finestra)
        v1 = e1 >= 0
        x1 = torch.where(v1, g.origen[e1.clamp(min=0)], torch.zeros_like(e1))
        t1 = talls.unsqueeze(1).expand(-1, k1)
        e2, _ = veins_entrada(g, x1.reshape(-1), t1.reshape(-1), k2, conf.finestra)
        e2 = torch.where(v1.reshape(-1, 1), e2, torch.full_like(e2, -1)).reshape(-1, k1, k2)
        return e1, e2
    e1, x1, _ = veins_dos_sentits(g, arrels, talls, k1, conf.finestra)
    v1 = e1 >= 0
    t1 = talls.unsqueeze(1).expand_as(e1)
    e2, _, _ = veins_dos_sentits(g, x1.reshape(-1), t1.reshape(-1), k2, conf.finestra)
    e2 = torch.where(v1.reshape(-1, 1), e2, torch.full_like(e2, -1)).reshape(*e1.shape, -1)
    return e1, e2


class Gnn:
    """E5 o E6 carregada (reconstruccio_gnn.carrega)."""

    def __init__(self, nom, xarxa, ent, mapa, referencia, mitjana, desviacio):
        self.nom, self.xarxa, self.ent = nom, xarxa, ent
        self.mapa, self.referencia = mapa, referencia
        self.mitjana, self.desviacio = mitjana, desviacio
        self.g1 = noms_grup1()
        self.cheque = indicador_format(mapa, FORMAT_CONTRAFACTUAL)

    def logit_files(self, files: np.ndarray) -> np.ndarray:
        from tfm_aml.models.reconstruccio_gnn import logits

        return logits(self.xarxa, self.ent, files).astype(np.float64)

    def prepara(self, fila: int) -> dict:
        import torch

        ent = self.ent
        objectiu = torch.as_tensor([fila], dtype=torch.int64, device=ent.g.dispositiu)
        with torch.no_grad():
            b = ent.arq.fes_lot(ent.g, ent.dades, objectiu, ent.conf)
        e1, e2 = arestes_arbre(self.nom, ent.g, objectiu, ent.conf)
        if not torch.equal((e1 >= 0).float(), b["m1"]) or not torch.equal(
            (e2 >= 0).float(), b["m2"]
        ):
            raise SystemExit(f"{self.nom}: les arestes de l'arbre no coincideixen amb el lot.")
        e1n, e2n = e1.cpu().numpy(), e2.cpu().numpy()
        unics = np.unique(np.concatenate([e1n.ravel(), e2n.ravel()]))
        unics = unics[unics >= 0]

        def posicio(e):
            return torch.as_tensor(
                np.where(e >= 0, np.searchsorted(unics, e), len(unics)), device=ent.g.dispositiu
            )

        return {"fila": fila, "b": b, "arestes": unics, "p1": posicio(e1n), "p2": posicio(e2n)}

    def elements(self, e: dict) -> list[str]:
        return [*self.g1, *(f"{PREFIX_ARESTA}{a}" for a in e["arestes"])]

    def importancies(self, e: dict) -> np.ndarray:
        noms = self.elements(e)
        lg = self.logits(e, [set()] + [{n} for n in noms], [False] * (len(noms) + 1))
        return lg[0] - lg[1:]

    def logits(self, e: dict, conjunts: list, contrafactual: list) -> np.ndarray:
        sortida = []
        for inici in range(0, len(conjunts), LOT_REPLIQUES):
            tros = slice(inici, inici + LOT_REPLIQUES)
            sortida.append(self.logits_lot(e, conjunts[tros], contrafactual[tros]))
        return np.concatenate(sortida)

    def logits_lot(self, e: dict, conjunts: list, contrafactual: list) -> np.ndarray:
        import torch

        b, n_arestes, r = e["b"], len(e["arestes"]), len(conjunts)
        dispositiu = self.ent.g.dispositiu
        treu = np.zeros((r, n_arestes + 1), bool)
        objectiu = b["objectiu"].repeat(r, 1).clone()
        index_aresta = {f"{PREFIX_ARESTA}{a}": i for i, a in enumerate(e["arestes"])}
        for i, conjunt in enumerate(conjunts):
            for nom in conjunt:
                if nom in index_aresta:
                    treu[i, index_aresta[nom]] = True
                elif nom in self.mapa:
                    columnes = self.mapa[nom]["columnes"]
                    objectiu[i, columnes] = torch.as_tensor(self.referencia[nom], device=dispositiu)
            if contrafactual[i]:
                columnes = self.mapa["g1_format"]["columnes"]
                objectiu[i, columnes] = torch.as_tensor(self.cheque, device=dispositiu)
        conserva = torch.as_tensor(~treu, device=dispositiu)
        index = torch.cat([torch.zeros(r, dtype=torch.int64), torch.ones(r, dtype=torch.int64)]).to(
            dispositiu
        )
        lot = {k: v[index] for k, v in b.items() if k != "objectiu"}
        m1 = conserva[:, e["p1"]].transpose(0, 1).reshape(2 * r, *e["p1"].shape[1:])
        m2 = conserva[:, e["p2"]].transpose(0, 1).reshape(2 * r, *e["p2"].shape[1:])
        lot["m1"] = lot["m1"] * m1.float()
        lot["m2"] = lot["m2"] * m2.float()
        lot["objectiu"] = objectiu
        with torch.no_grad():
            return self.xarxa(lot).double().cpu().numpy()


class Combinacio:
    """comb_s6_e6: mitjana dels logits estandarditzats d'un arbre i una GNN."""

    def __init__(self, nom, arbre: Arbre, gnn: Gnn, mitjana, desviacio):
        self.nom, self.arbre, self.gnn = nom, arbre, gnn
        self.mitjana, self.desviacio = mitjana, desviacio

    def z(self, la, lg) -> np.ndarray:
        a, g = self.arbre, self.gnn
        return ((la - a.mitjana) / a.desviacio + (lg - g.mitjana) / g.desviacio) / 2

    def logit_files(self, files) -> np.ndarray:
        return self.z(self.arbre.logit_files(files), self.gnn.logit_files(files))

    def prepara(self, fila: int) -> dict:
        return {"fila": fila, "a": self.arbre.prepara(fila), "g": self.gnn.prepara(fila)}

    def elements(self, e: dict) -> list[str]:
        vistos = dict.fromkeys(self.arbre.elements(e["a"]))
        vistos.update(dict.fromkeys(self.gnn.elements(e["g"])))
        return list(vistos)

    def importancies(self, e: dict) -> np.ndarray:
        noms = self.elements(e)
        total = dict.fromkeys(noms, 0.0)
        ia = self.arbre.importancies(e["a"]) / (2 * self.arbre.desviacio)
        for n, v in zip(self.arbre.elements(e["a"]), ia, strict=True):
            total[n] += float(v)
        ig = self.gnn.importancies(e["g"]) / (2 * self.gnn.desviacio)
        for n, v in zip(self.gnn.elements(e["g"]), ig, strict=True):
            total[n] += float(v)
        return np.array([total[n] for n in noms])

    def logits(self, e: dict, conjunts: list, contrafactual: list) -> np.ndarray:
        la = self.arbre.logits(e["a"], conjunts, contrafactual)
        lg = self.gnn.logits(e["g"], conjunts, contrafactual)
        return self.z(la, lg)


# Una alerta

CLAUS_COINCIDENCIA = (
    "n_intent_arbre",
    "precisio5",
    "esperat5",
    "precisio5_comptes",
    "esperat5_comptes",
    "encert1",
)


def arestes_de(e: dict) -> np.ndarray:
    return e["g"]["arestes"] if "g" in e else e.get("arestes", np.zeros(0, np.int64))


def coincidencia(arestes_ordenades, arestes, intent_alerta: int, intent, en_comptes) -> dict:
    """Coincidència dels k arestes més importants amb l'intent i amb els seus comptes."""
    dins = intent[arestes] == intent_alerta
    dins_comptes = en_comptes(arestes)
    k = min(K_REGLA, len(arestes))
    top = arestes_ordenades[:k]
    return {
        "n_intent_arbre": float(dins.sum()),
        "precisio5": float(np.mean(intent[top] == intent_alerta)),
        "esperat5": float(dins.mean()),
        "precisio5_comptes": float(np.mean(en_comptes(top))),
        "esperat5_comptes": float(dins_comptes.mean()),
        "encert1": float(intent[top[0]] == intent_alerta),
    }


def explica_alerta(ev, fila: int, tall: float, dades: dict) -> tuple[dict, list]:
    """Importàncies, proves de pertorbació, contrafactual i coincidència d'una alerta."""
    e = ev.prepara(fila)
    noms = ev.elements(e)
    importancia = ev.importancies(e)
    ordre = np.argsort(-importancia, kind="stable")
    generador = np.random.default_rng([LLAVOR, fila])
    conjunts, contrafactual = [set()], [False]
    for k in KS:
        conjunts.append({noms[j] for j in ordre[: min(k, len(noms))]})
    for k in KS:
        for _ in range(ATZAR):
            tria = generador.choice(len(noms), min(k, len(noms)), replace=False)
            conjunts.append({noms[j] for j in tria})
    conjunts.append(set())
    contrafactual += [False] * (len(conjunts) - 2) + [True]
    lg = ev.logits(e, conjunts, contrafactual)
    fila_resultat = resum_pertorbacio(lg, tall, ev.desviacio)
    fila_resultat.update(quotes(noms, importancia, dades.get("families")))
    fila_resultat["n_context"] = int(sum(not n.startswith("g1_") for n in noms))
    fila_resultat["grup1_top5"] = int(sum(noms[j].startswith("g1_") for j in ordre[:K_REGLA]))
    fila_resultat.update(dict.fromkeys(CLAUS_COINCIDENCIA, float("nan")))
    arestes = arestes_de(e)
    if len(arestes) and dades["intent"][fila] >= 0:
        valor = dict(zip(noms, importancia, strict=True))
        ordenades = sorted(arestes, key=lambda a: -valor[f"{PREFIX_ARESTA}{a}"])
        fila_resultat.update(
            coincidencia(
                np.array(ordenades),
                arestes,
                int(dades["intent"][fila]),
                dades["intent"],
                dades["en_comptes"](int(dades["intent"][fila])),
            )
        )
    principals = [
        (posicio, noms[j], float(importancia[j])) for posicio, j in enumerate(ordre[:PRINCIPALS])
    ]
    return fila_resultat, principals


def resum_pertorbacio(lg: np.ndarray, tall: float, desviacio: float) -> dict:
    base = lg[0]
    sortida = {"logit": float(base)}
    for i, k in enumerate(KS):
        top = lg[1 + i]
        inici = 1 + len(KS) + i * ATZAR
        atzar = lg[inici : inici + ATZAR]
        sortida[f"caiguda_top{k}"] = float((base - top) / desviacio)
        sortida[f"caiguda_atzar{k}"] = float(np.mean(base - atzar) / desviacio)
        sortida[f"viu_top{k}"] = float(top >= tall)
        sortida[f"viu_atzar{k}"] = float(np.mean(atzar >= tall))
    sortida["caiguda_ach"] = float((base - lg[-1]) / desviacio)
    sortida["viu_ach"] = float(lg[-1] >= tall)
    return sortida


def quotes(noms, importancia, families_arbre) -> dict:
    absoluta = np.abs(importancia)
    total = absoluta.sum()
    sortida = {f"quota_{v}": 0.0 for v in FAMILIES.values()}
    for n, a in zip(noms, absoluta, strict=True):
        sortida[f"quota_{FAMILIES[familia_element(n, families_arbre)]}"] += float(a)
    if total > 0:
        sortida = {k: v / total for k, v in sortida.items()}
    return sortida


# Un model en un plec


def alertes_model(ev, plec) -> tuple[np.ndarray, float]:
    """Les k alertes del plec segons el logit exacte i el logit de l'última alerta."""
    from tfm_aml.avaluacio.metriques import n_alertes

    u = ev.logit_files(plec.prova)
    k = int(n_alertes(plec.dies_prova, ALERTES_DIA, len(u)))
    ordre = np.argsort(-u, kind="stable")[:k]
    return plec.prova[ordre], float(u[ordre[-1]])


def explica_model(nom: str, ev, plec, dades: dict, ctx) -> tuple[list, list]:
    inici = time.perf_counter()
    alertes, tall = alertes_model(ev, plec)
    if isinstance(ev, Arbre):
        ev.calcula_importancies(alertes)
    elif isinstance(ev, Combinacio):
        ev.arbre.calcula_importancies(alertes)
    files, principals = [], []
    for fila in alertes:
        r, p = explica_alerta(ev, int(fila), tall, dades)
        r.update(
            model=nom,
            plec=plec.nom,
            fila=int(fila),
            etiqueta=int(ctx.y[fila]),
            intent=int(ctx.intent[fila]),
            tipologia=ctx.noms_tipologies[int(ctx.tipologia[fila])],
            format_ach=bool(dades["format"][fila] == codi_format(FORMAT_ORIGINAL)),
        )
        files.append(r)
        principals += [
            {
                "model": nom,
                "plec": plec.nom,
                "fila": int(fila),
                "posicio": i,
                "element": n,
                "importancia": v,
            }
            for i, n, v in p
        ]
    registre.info(
        f"{nom} {plec.nom}: {len(alertes)} alertes explicades, {np.mean(ctx.y[alertes]):.1%} "
        f"positives, {time.perf_counter() - inici:.0f} s"
    )
    return files, principals


# Dades comunes


def dades_avaluacio(ctx) -> dict:
    """Intent de cada fila, comptes de cada intent i format: només per avaluar."""
    from tfm_aml.eda.comu import carrega_taula
    from tfm_aml.models.analisi_errors import codis_comptes
    from tfm_aml.variables.minimes import ORDRE_FORMATS

    taula = (
        carrega_taula()
        .select("id_transaccio", "compte_origen", "compte_desti", "payment_format")
        .sort("id_transaccio")
    )
    if taula.height != len(ctx.y):
        raise SystemExit("La taula d'avaluació no té les mateixes files que el context.")
    origen, desti = codis_comptes(taula)
    codis = dict(zip(ORDRE_FORMATS, range(len(ORDRE_FORMATS)), strict=True))
    formats = taula["payment_format"].replace_strict(codis, default=-1).to_numpy()
    comptes: dict[int, set] = {}
    for f in np.flatnonzero(ctx.intent >= 0):
        comptes.setdefault(int(ctx.intent[f]), set()).update((int(origen[f]), int(desti[f])))

    def en_comptes(intent_alerta: int):
        conjunt = np.array(sorted(comptes.get(intent_alerta, set())), dtype=np.int64)

        def dins(arestes):
            arestes = np.asarray(arestes, np.int64)
            return np.logical_and(
                np.isin(origen[arestes], conjunt), np.isin(desti[arestes], conjunt)
            )

        return dins

    return {"intent": ctx.intent, "en_comptes": en_comptes, "format": formats.astype(np.int64)}


def arbre_plec(nom: str, x, noms, ctx, plec, dispositiu: str) -> Arbre:
    from tfm_aml.models.explicabilitat import font_nova, reconstrueix

    font = font_nova()
    booster, arbres, dif, _ = reconstrueix(
        font.info(nom, plec.nom), font.prova(nom, plec.nom), x, ctx.y, plec, dispositiu
    )
    registre.info(f"{nom} {plec.nom}: reconstruït, {arbres} arbres, diferència {dif:.1e}")
    mitjana, desviacio = estandard_validacio(nom, plec.nom)
    return Arbre(
        nom,
        booster,
        arbres,
        x,
        noms,
        referencia_arbre(x, noms, plec.entrenament),
        mitjana,
        desviacio,
    )


def gnn_plec(nom: str, rec: dict, plec) -> Gnn:
    from tfm_aml.models.reconstruccio_gnn import carrega

    xarxa, ent = carrega(nom, rec, plec)
    mapa = mapa_grup1(rec["x"], rec["noms"], plec.entrenament)
    generador = np.random.default_rng(LLAVOR)
    mostra = np.sort(
        generador.choice(plec.entrenament, min(MOSTRA_REFERENCIA, len(plec.entrenament)), False)
    )
    import torch

    xa_mostra = ent.xa[torch.as_tensor(mostra, device=ent.xa.device)].cpu().numpy()
    mitjana, desviacio = estandard_validacio(nom, plec.nom)
    registre.info(f"{nom} {plec.nom}: carregada, paritat de la prova comprovada")
    return Gnn(nom, xarxa, ent, mapa, referencia_grup1(xa_mostra, mapa), mitjana, desviacio)


def families_arbre(noms) -> dict:
    from tfm_aml.models.explicabilitat import families

    return families([n for n in noms if not n.startswith(("gfp_", "gfpi_", "gfpa_"))])


# Tasca d'explicació


def necessaris(models) -> set:
    sortida = set(models)
    for c, components in COMBINACIO.items():
        if c in sortida:
            sortida.update(components)
    return sortida


def matriu_arbre(nom: str, ctx) -> tuple[np.ndarray, list[str]]:
    from tfm_aml.models import gbdt, variants
    from tfm_aml.models.escala import carrega_matriu

    variant = ARBRES[nom]
    noms = gbdt.columnes("e4") if variant is None else variants.columnes("e4", variant)
    return carrega_matriu(noms, ctx), noms


def explica_plec(models, plec, ctx, dades, x_s6, rec, dispositiu) -> tuple[list, list]:
    """E4_s6, les GNN i la combinació en un plec (l'E4b va a part per la memòria)."""
    import torch

    cal = necessaris(models)
    files, principals = [], []
    avaluadors: dict = {}
    if "e4_s6" in cal:
        avaluadors["e4_s6"] = arbre_plec("e4_s6", x_s6[0], x_s6[1], ctx, plec, dispositiu)
    for nom in GNN:
        if nom in cal:
            avaluadors[nom] = gnn_plec(nom, rec, plec)
    for nom, (a, g) in COMBINACIO.items():
        if nom in cal:
            mitjana, desviacio = estandard_validacio(nom, plec.nom)
            avaluadors[nom] = Combinacio(nom, avaluadors[a], avaluadors[g], mitjana, desviacio)
    families = families_arbre(x_s6[1]) if x_s6 is not None else None
    for nom in [m for m in MODELS if m in models and m in avaluadors]:
        f, p = explica_model(nom, avaluadors[nom], plec, {**dades, "families": families}, ctx)
        files += f
        principals += p
    del avaluadors
    if rec is not None and rec["disp"] == "cuda":
        torch.cuda.empty_cache()
    return files, principals


def explica_e4b(ctx, plecs, dades, dispositiu) -> tuple[list, list]:
    nom = "e4_gfp_alea"
    x, noms = matriu_arbre(nom, ctx)
    files, principals = [], []
    for plec in plecs:
        ev = arbre_plec(nom, x, noms, ctx, plec, dispositiu)
        f, p = explica_model(nom, ev, plec, {**dades, "families": families_arbre(noms)}, ctx)
        files += f
        principals += p
    del x
    return files, principals


def explica(arguments: list[str]) -> int:
    """Tasca «bloc9 explica»."""
    lector = argparse.ArgumentParser(prog="bloc9 explica")
    lector.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    from tfm_aml.models import e5, gnn
    from tfm_aml.models.escala import assegura_especificacio
    from tfm_aml.models.paritat import context_prova
    from tfm_aml.models.reconstruccio_gnn import recursos

    assegura_especificacio(DECISIO, signatura())
    inici = time.perf_counter()
    cal = necessaris(opcions.models)
    disp = e5.dispositiu(opcions.dispositiu) if cal.intersection(GNN) else opcions.dispositiu
    gnn.prepara_determinisme()
    ctx, plecs, _ = context_prova()
    dades = dades_avaluacio(ctx)
    files, principals = [], []
    if "e4_gfp_alea" in opcions.models:
        files, principals = explica_e4b(ctx, plecs, dades, opcions.dispositiu)
    x_s6 = matriu_arbre("e4_s6", ctx) if "e4_s6" in cal else None
    gnns = [m for m in GNN if m in cal]
    rec = recursos(ctx, disp, gnns) if gnns else None
    for plec in plecs:
        f, p = explica_plec(opcions.models, plec, ctx, dades, x_s6, rec, opcions.dispositiu)
        files += f
        principals += p
    CARPETA.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(files).write_parquet(CARPETA / "alertes.parquet")
    pl.DataFrame(principals).write_parquet(CARPETA / "principals.parquet")
    segons = time.perf_counter() - inici
    resum = {"models": opcions.models, "signatura": signatura(), "segons": segons}
    (CARPETA / "resum.json").write_text(json.dumps(resum, indent=2), encoding="utf-8")
    registre.info(f"Escrit: {CARPETA} (alertes.parquet i principals.parquet), {segons:.0f} s")
    return 0


# Informe (regles de D25)


def grups_bootstrap(t: pl.DataFrame) -> np.ndarray:
    """Intent per als positius amb tipologia; cada una de les altres alertes és el seu grup."""
    intent = t["intent"].to_numpy()
    positiu = np.logical_and(t["etiqueta"].to_numpy() == 1, intent >= 0)
    return np.where(positiu, intent, -1 - np.arange(len(intent)))


def interval_mitjana(valors, grups, repliques: int = REPLIQUES) -> tuple[float, float]:
    valors = np.asarray(valors, np.float64)
    unics, grup = np.unique(grups, return_inverse=True)
    generador = np.random.default_rng(LLAVOR)
    mitjanes = np.empty(repliques)
    for r in range(repliques):
        pesos = np.bincount(generador.integers(0, len(unics), len(unics)), minlength=len(unics))
        w = pesos[grup].astype(np.float64)
        mitjanes[r] = (w * valors).sum() / w.sum()
    baix, alt = np.quantile(mitjanes, [0.025, 0.975])
    return float(baix), float(alt)


def text_regla(si: bool, verb: str) -> str:
    return f"{verb} l'atzar" if si else "no es distingeix de l'atzar"


def seccio_fidelitat(t: pl.DataFrame, informe) -> dict:
    informe("")
    informe(
        "A. Fidelitat: caiguda del logit (desviacions de validació) en treure els k elements més "
        "importants i 20 conjunts aleatoris; supervivència de l'alerta"
    )
    resultats = {}
    for model in [m for m in MODELS if m in set(t["model"].to_list())]:
        s = t.filter(pl.col("model") == model)
        informe(f"  {model} ({s.height} alertes, {s['etiqueta'].mean():.1%} positives):")
        for k in KS:
            informe(
                f"    k {k}: caiguda {s[f'caiguda_top{k}'].mean():.3f} contra "
                f"{s[f'caiguda_atzar{k}'].mean():.3f} a l'atzar; sobreviuen "
                f"{s[f'viu_top{k}'].mean():.1%} contra {s[f'viu_atzar{k}'].mean():.1%}"
            )
        dif = (s[f"caiguda_top{K_REGLA}"] - s[f"caiguda_atzar{K_REGLA}"]).to_numpy()
        baix, alt = interval_mitjana(dif, grups_bootstrap(s))
        fidel = baix > 0
        informe(
            f"    regla AC: diferència a k {K_REGLA} {dif.mean():+.3f} [{baix:+.3f}, {alt:+.3f}]: "
            f"{text_regla(fidel, 'més fidel que')}"
        )
        resultats[f"D25 regla AC {model}"] = "sí" if fidel else "no"
    return resultats


def seccio_coincidencia(t: pl.DataFrame, informe) -> dict:
    informe("")
    informe(
        f"B. Coincidència amb el patró documentat (positius amb tipologia alertats; {K_REGLA} "
        "arestes més importants; la regla AD només mira els arbres amb alguna aresta de l'intent)"
    )
    resultats = {}
    for model in [m for m in MODELS if m in set(t["model"].to_list())]:
        s = t.filter(
            (pl.col("model") == model) & (pl.col("etiqueta") == 1) & (pl.col("intent") >= 0)
        )
        amb = s.filter(pl.col("precisio5").is_not_nan())
        if not amb.height:
            continue
        visible = amb.filter(pl.col("n_intent_arbre") > 0)
        informe(
            f"  {model}: {s.height} positius amb tipologia alertats, {amb.height} amb context i "
            f"{visible.height} ({visible.height / s.height:.1%}) amb alguna aresta de l'intent a "
            "l'arbre"
        )
        if visible.height:
            informe(
                f"    amb l'intent a l'arbre: precisió {visible['precisio5'].mean():.3f} contra "
                f"{visible['esperat5'].mean():.3f} a l'atzar; amb comptes "
                f"{visible['precisio5_comptes'].mean():.3f} contra "
                f"{visible['esperat5_comptes'].mean():.3f}; la primera aresta és de l'intent "
                f"{visible['encert1'].mean():.1%}"
            )
        if model in MODELS_AD:
            resultats[f"D25 regla AD {model}"] = regla_ad(visible, informe)
        for tip in sorted(set(visible["tipologia"].to_list())):
            u = visible.filter(pl.col("tipologia") == tip)
            informe(
                f"    {tip}: {u.height}, precisió {u['precisio5'].mean():.3f} contra "
                f"{u['esperat5'].mean():.3f}"
            )
    return resultats


def regla_ad(visible: pl.DataFrame, informe) -> str:
    if visible.height < MINIM_AD:
        informe(f"    regla AD: {visible.height} alertes, menys de {MINIM_AD}: massa pocs casos")
        return "massa pocs casos"
    dif = (visible["precisio5"] - visible["esperat5"]).to_numpy()
    baix, alt = interval_mitjana(dif, visible["intent"].to_numpy())
    coincideix = baix > 0
    informe(
        f"    regla AD: diferència {dif.mean():+.3f} [{baix:+.3f}, {alt:+.3f}]: "
        f"{text_regla(coincideix, 'coincideix més que')}"
    )
    return "sí" if coincideix else "no"


def seccio_contrafactual(t: pl.DataFrame, informe) -> None:
    informe("")
    informe(
        f"C. Contrafactual: la transacció alertada passa d'{FORMAT_ORIGINAL} a "
        f"{FORMAT_CONTRAFACTUAL}"
    )
    for model in [m for m in MODELS if m in set(t["model"].to_list())]:
        s = t.filter((pl.col("model") == model) & pl.col("format_ach"))
        if not s.height:
            continue
        positius = s.filter(pl.col("etiqueta") == 1)
        dels_positius = (
            f"dels positius {positius['viu_ach'].mean():.1%}" if positius.height else "cap positiu"
        )
        informe(
            f"  {model}: {s.height} alertes {FORMAT_ORIGINAL}; en sobreviuen "
            f"{s['viu_ach'].mean():.1%} ({dels_positius}); caiguda mitjana "
            f"{s['caiguda_ach'].mean():.2f} desviacions"
        )


def seccio_quotes(t: pl.DataFrame, informe) -> None:
    informe("")
    informe("D. Quota de la importància per família (mitjana de les alertes)")
    for model in [m for m in MODELS if m in set(t["model"].to_list())]:
        s = t.filter(pl.col("model") == model)
        parts = [
            f"{nom} {s[f'quota_{clau}'].mean():.1%}"
            for nom, clau in FAMILIES.items()
            if s[f"quota_{clau}"].mean() > 0
        ]
        informe(
            f"  {model}: {', '.join(parts)}; variables del grup 1 entre les 5 primeres "
            f"{s['grup1_top5'].mean():.2f}"
        )


def informe_tasca(arguments: list[str]) -> int:
    """Tasca «bloc9 informe»."""
    argparse.ArgumentParser(prog="bloc9 informe").parse_args(arguments)
    from tfm_aml.avaluacio.informe_protocol import Informe
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    ruta = CARPETA / "alertes.parquet"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: executa abans «bloc9 explica».")
    t = pl.read_parquet(ruta)
    informe = Informe()
    informe(f"Explicabilitat de D25 (signatura {signatura()[:12]})")
    resultats = seccio_fidelitat(t, informe)
    resultats.update(seccio_coincidencia(t, informe))
    seccio_contrafactual(t, informe)
    seccio_quotes(t, informe)
    informe("")
    informe("Decisions de D25:")
    for clau, valor in resultats.items():
        informe(f"  {clau}: {valor}")
    (CARPETA / "informe.txt").write_text("\n".join(informe.linies) + "\n", encoding="utf-8")
    registre.info(f"Escrit: {CARPETA / 'informe.txt'}")
    return 0
