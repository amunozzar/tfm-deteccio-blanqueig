"""Bloc 10a (D26): l'E6 en flux, amb un graf que creix lot a lot.

El servei només té les transaccions que ja ha rebut. Per a cada lot d'un minut m:

  1. Els atributs del grup 1 es preparen amb els estadístics desats del paquet (els mateixos que
     e5.atributs_arestes ajusta amb l'entrenament del plec).
  2. Els ports es calculen amb l'estat incremental de cada compte (ordre de primera aparició de
     les contraparts, amb la clau de D20 dins del minut). Una parella nova del minut rep el nombre
     de contraparts anteriors més 1, com a graf_temporal.ports_costat.
  3. El graf de puntuació conté les arestes de [m - 1440, m) i les del lot. El mostrejador només
     agafa arestes de minuts anteriors al tall, de manera que les del lot no es veuen entre elles.
  4. Després de puntuar, el lot entra a l'estat (ports i memòria de 24 h).

Amb aquesta construcció, les puntuacions han de coincidir amb les de fora de línia: és la prova
que el flux no fa servir cap informació futura (regla AG de D26).
"""

from collections import deque

import numpy as np

FINESTRA_MINUTS = 1440


# Atributs del grup 1 amb estadístics congelats


def ajusta_atributs(x: np.ndarray, noms: list[str], index_e: np.ndarray) -> dict:
    """Estadístics de e5.atributs_arestes, calculats amb les files d'entrenament."""
    from tfm_aml.models.logistica import CATEGORIQUES, NUMERIQUES

    estat = {"numeriques": {}, "categoriques": {}}
    for nom in NUMERIQUES:
        c = x[:, noms.index(nom)].astype(np.float64)
        e = c[index_e]
        mediana = float(np.nanmedian(e))
        e = np.where(np.isnan(e), mediana, e)
        estat["numeriques"][nom] = {
            "mediana": mediana,
            "mitjana": float(e.mean()),
            "desviacio": float(max(e.std(), 1e-6)),
        }
    for nom in CATEGORIQUES:
        c = np.nan_to_num(x[index_e, noms.index(nom)], nan=-1).astype(np.int64)
        estat["categoriques"][nom] = [int(v) for v in np.unique(c)]
    return estat


def aplica_atributs(x: np.ndarray, noms: list[str], estat: dict) -> np.ndarray:
    """Mateixa transformació que e5.atributs_arestes, amb els estadístics desats."""
    from tfm_aml.models.logistica import BINARIES, CATEGORIQUES, NUMERIQUES

    blocs = []
    for nom in NUMERIQUES:
        e = estat["numeriques"][nom]
        c = x[:, noms.index(nom)].astype(np.float64)
        c = np.where(np.isnan(c), e["mediana"], c)
        blocs.append(((c - e["mitjana"]) / e["desviacio"])[:, None])
    for nom in BINARIES:
        blocs.append(np.nan_to_num(x[:, [noms.index(nom)]].astype(np.float64)))
    for nom in CATEGORIQUES:
        c = np.nan_to_num(x[:, noms.index(nom)], nan=-1).astype(np.int64)
        for valor in estat["categoriques"][nom]:
            blocs.append((c == valor).astype(np.float64)[:, None])
    return np.ascontiguousarray(np.hstack(blocs).astype(np.float32))


# Ports incrementals


class Ports:
    """Ordre de primera aparició de les contraparts de cada compte, en un sol sentit."""

    def __init__(self):
        self.rang: dict = {}  # node: {contrapart: rang}

    def calcula(self, node, contrapart) -> np.ndarray:
        """Ports de les arestes d'un lot d'un sol minut, amb l'estat anterior al lot."""
        sortida = np.empty(len(node), np.int64)
        for i, (a, c) in enumerate(zip(node, contrapart, strict=True)):
            coneguts = self.rang.get(a)
            if coneguts is None:
                sortida[i] = 1
            else:
                sortida[i] = coneguts.get(c, len(coneguts) + 1)
        return sortida

    def actualitza(self, node, contrapart, clau) -> None:
        """Afegeix les parelles noves del lot en l'ordre de la clau de la seva primera aresta."""
        noves: dict = {}
        for a, c, k in zip(node, contrapart, clau, strict=True):
            coneguts = self.rang.get(a)
            if coneguts is not None and c in coneguts:
                continue
            parella = (a, c)
            if parella not in noves or k < noves[parella]:
                noves[parella] = k
        for (a, c), _ in sorted(noves.items(), key=lambda e: (e[0][0], e[1])):
            coneguts = self.rang.setdefault(a, {})
            coneguts[c] = len(coneguts) + 1


# Estat del servei de l'E6


class EstatGnn:
    """Memòria de les arestes de les últimes 24 h i ports de tot l'historial."""

    def __init__(self, xarxa, conf, arq, atributs: dict, noms_g1: list[str], dispositiu: str):
        self.xarxa, self.conf, self.arq = xarxa, conf, arq
        self.atributs, self.noms_g1, self.dispositiu = atributs, noms_g1, dispositiu
        self.codis: dict = {}
        self.ports_entrada, self.ports_sortida = Ports(), Ports()
        # (minut, origen, desti, xa, port_entrada, port_sortida, identificadors)
        self.memoria: deque = deque()
        self.pendent = None
        self.entorn = None  # graf de l'últim lot puntuat (per explicar-ne les alertes)
        self.ids_graf = None

    def codi(self, compte) -> int:
        codi = self.codis.get(compte)
        if codi is None:
            codi = self.codis[compte] = len(self.codis)
        return codi

    def prepara(self, ids, origens, destins, minut: int, x_g1: np.ndarray) -> None:
        """Atributs i ports del lot amb l'estat anterior. No actualitza l'estat."""
        from tfm_aml.variables.gfp import barreja

        if self.pendent is not None:
            raise RuntimeError("Falta actualitza() del lot anterior.")
        o = np.array([self.codi(a) for a in origens], np.int64)
        d = np.array([self.codi(a) for a in destins], np.int64)
        clau = barreja(np.asarray(ids, np.int64))
        self.pendent = {
            "minut": int(minut),
            "origen": o,
            "desti": d,
            "clau": clau,
            "xa": aplica_atributs(x_g1, self.noms_g1, self.atributs),
            "port_entrada": self.ports_entrada.calcula(d, o),
            "port_sortida": self.ports_sortida.calcula(o, d),
            "ids": np.asarray(ids, np.int64),
        }

    def logits(self, seleccio=None) -> np.ndarray:
        """Logits (abans de la sigmoide) de les arestes del lot preparat, o de les seleccionades."""
        import torch

        from tfm_aml.models.e6 import dades_e6
        from tfm_aml.models.graf_temporal import Graf, ordenacio
        from tfm_aml.models.reconstruccio_gnn import Entorn, logits

        p = self.pendent
        m = p["minut"]
        while self.memoria and self.memoria[0][0] < m - FINESTRA_MINUTS:
            self.memoria.popleft()
        blocs = [*self.memoria, self.bloc_pendent()]
        n_lot = len(p["origen"])
        if not n_lot:
            return np.zeros(0, np.float32)
        disp = self.dispositiu
        o = torch.as_tensor(np.concatenate([b[1] for b in blocs]), device=disp)
        d = torch.as_tensor(np.concatenate([b[2] for b in blocs]), device=disp)
        mi = torch.as_tensor(
            np.concatenate([np.full(len(b[1]), b[0], np.int64) for b in blocs]), device=disp
        )
        escala = int(mi.max()) + 2
        n_nodes = int(torch.maximum(o.max(), d.max())) + 1
        g = Graf(o, d, mi, n_nodes, escala, *ordenacio(d, mi, escala), *ordenacio(o, mi, escala))
        xa = torch.as_tensor(np.concatenate([b[3] for b in blocs]), device=disp)
        dades = dades_e6(
            xa, np.concatenate([b[4] for b in blocs]), np.concatenate([b[5] for b in blocs])
        )
        ent = Entorn("e6", g, dades, self.conf, self.arq, xa)
        self.entorn = ent
        self.ids_graf = np.concatenate([b[6] for b in blocs])
        index = np.arange(len(o) - n_lot, len(o))
        return logits(self.xarxa, ent, index if seleccio is None else index[seleccio])

    def bloc_pendent(self) -> tuple:
        p = self.pendent
        return (
            p["minut"],
            p["origen"],
            p["desti"],
            p["xa"],
            p["port_entrada"],
            p["port_sortida"],
            p["ids"],
        )

    def actualitza(self) -> None:
        p = self.pendent
        if p is None:
            raise RuntimeError("actualitza() sense cap prepara() previ.")
        self.ports_entrada.actualitza(p["desti"], p["origen"], p["clau"])
        self.ports_sortida.actualitza(p["origen"], p["desti"], p["clau"])
        if len(p["origen"]):
            self.memoria.append(self.bloc_pendent())
        while self.memoria and self.memoria[0][0] < p["minut"] - FINESTRA_MINUTS:
            self.memoria.popleft()
        self.pendent = None
