"""Bloc 7a: graf temporal estricte per a les GNN (E5 i E6).

Les arestes són les transaccions (de compte d'origen a compte de destí) i porten el minut des de
l'inici de les dades. Una aresta objectiu del minut m només veu el graf de la finestra [m - W, m):
les arestes dels minuts anteriors, mai les del mateix minut. És la regla del Bloc 4 i del servei per
microlots de 60 s, i fa que l'ordre de les files del CSV dins del minut (D20) no hi pugui entrar.
La finestra W és de 24 hores, igual que l'arrencada del protocol i la finestra del GFP (D19), de
manera que tots els veïnatges són complets des del primer minut d'entrenament.

Mostreig: per a cada node i tall, els k veïns d'entrada més recents dins de la finestra (Rossi et
al., 2020). És determinista, de manera que l'entrenament i la puntuació veuen exactament el mateix
veïnatge i el resultat no depèn de cap mostra aleatòria. Els graus d'entrada i de sortida de la
finestra es compten sencers, sense truncar.

Implementació: dues ordenacions de les arestes, per (destí, minut, id) i per (origen, minut, id),
amb la clau node * M + minut. Les arestes d'un node anteriors al tall m són un interval contigu
d'aquesta ordenació, que es troba amb dues cerques binàries (torch.searchsorted), també a la GPU.
"""

from dataclasses import dataclass

import numpy as np
import torch

FINESTRA_MINUTS = 1440


@dataclass
class Graf:
    origen: torch.Tensor
    desti: torch.Tensor
    minut: torch.Tensor
    n_nodes: int
    escala: int
    ordre_entrada: torch.Tensor
    clau_entrada: torch.Tensor
    ordre_sortida: torch.Tensor
    clau_sortida: torch.Tensor

    @property
    def dispositiu(self) -> torch.device:
        return self.origen.device


def ordenacio(node: torch.Tensor, minut: torch.Tensor, escala: int):
    """Ordre estable de les arestes per (node, minut, id) i la clau ordenada corresponent."""
    clau = node * escala + minut
    ordre = torch.argsort(clau, stable=True)
    return ordre, clau[ordre].contiguous()


def construeix(origen, desti, minut, dispositiu: str = "cpu") -> Graf:
    """Graf a partir de vectors alineats per aresta (l'índex de l'aresta és la fila del context).

    Arguments:
        origen, desti: codis enters dels comptes (de 0 a n_nodes - 1).
        minut: minut de cada aresta des de l'inici de les dades (enter no negatiu).
    """
    o = torch.as_tensor(np.asarray(origen), dtype=torch.int64, device=dispositiu)
    d = torch.as_tensor(np.asarray(desti), dtype=torch.int64, device=dispositiu)
    m = torch.as_tensor(np.asarray(minut), dtype=torch.int64, device=dispositiu)
    if len(m) and int(m.min()) < 0:
        raise ValueError("Els minuts han de ser no negatius.")
    escala = int(m.max()) + 2 if len(m) else 2
    n_nodes = int(torch.maximum(o.max(), d.max())) + 1 if len(o) else 0
    oe, ce = ordenacio(d, m, escala)
    os_, cs = ordenacio(o, m, escala)
    return Graf(o, d, m, n_nodes, escala, oe, ce, os_, cs)


def interval(clau: torch.Tensor, escala: int, nodes, talls, finestra: int):
    """Posicions [lo, hi) de les arestes del node amb minut dins de [tall - finestra, tall).

    Els límits es retallen a [0, escala - 1] perquè la clau d'un node no envaeixi la del següent.
    """
    inferior = torch.clamp(talls - finestra, min=0, max=escala - 1)
    superior = torch.clamp(talls, min=0, max=escala - 1)
    lo = torch.searchsorted(clau, nodes * escala + inferior)
    hi = torch.searchsorted(clau, nodes * escala + superior)
    return lo, torch.maximum(hi, lo)


def veins_entrada(g: Graf, nodes, talls, k: int, finestra: int = FINESTRA_MINUTS):
    """Les k arestes d'entrada més recents de cada node abans del seu tall (la més recent primer).

    Retorna:
        arestes: [N, k] amb l'índex de l'aresta o -1 on no n'hi ha.
        grau: [N] nombre total d'arestes d'entrada a la finestra (sense truncar).
    """
    lo, hi = interval(g.clau_entrada, g.escala, nodes, talls, finestra)
    passos = torch.arange(k, device=g.dispositiu)
    posicio = hi.unsqueeze(1) - 1 - passos.unsqueeze(0)
    valid = posicio >= lo.unsqueeze(1)
    arestes = torch.where(
        valid, g.ordre_entrada[posicio.clamp(min=0)], torch.full_like(posicio, -1)
    )
    return arestes, hi - lo


def graus(g: Graf, nodes, talls, finestra: int = FINESTRA_MINUTS):
    """Graus d'entrada i de sortida de cada node a la finestra anterior al seu tall."""
    lo_e, hi_e = interval(g.clau_entrada, g.escala, nodes, talls, finestra)
    lo_s, hi_s = interval(g.clau_sortida, g.escala, nodes, talls, finestra)
    return hi_e - lo_e, hi_s - lo_s


# Referència independent per a les proves de fuita


def veins_referencia(desti, minut, node: int, tall: int, k: int, finestra: int = FINESTRA_MINUTS):
    """Mateixa definició amb numpy i filtres booleans, sense ordenacions ni cerques binàries."""
    desti, minut = np.asarray(desti), np.asarray(minut)
    candidates = np.flatnonzero(
        (desti == node) & (minut < tall) & (minut >= max(tall - finestra, 0))
    )
    ordre = np.lexsort((-candidates, -minut[candidates]))
    triades = candidates[ordre][:k]
    return np.concatenate([triades, np.full(k - len(triades), -1)]), len(candidates)


def veins_sortida(g: Graf, nodes, talls, k: int, finestra: int = FINESTRA_MINUTS):
    """Les k arestes de sortida més recents de cada node abans del seu tall (pas invers, E6)."""
    lo, hi = interval(g.clau_sortida, g.escala, nodes, talls, finestra)
    passos = torch.arange(k, device=g.dispositiu)
    posicio = hi.unsqueeze(1) - 1 - passos.unsqueeze(0)
    valid = posicio >= lo.unsqueeze(1)
    arestes = torch.where(
        valid, g.ordre_sortida[posicio.clamp(min=0)], torch.full_like(posicio, -1)
    )
    return arestes, hi - lo


# Numeració de ports (E6)


def ports_costat(node, contrapart, minut, clau) -> np.ndarray:
    """Port de cada aresta al costat del node: l'ordre de primera aparició de la contrapart.

    Les parelles que ja havien aparegut en un minut anterior tenen el seu ordre de primera aparició
    (per minut i, dins del minut, per la clau aleatòria de D20, mai per l'ordre del fitxer). Una
    parella que apareix per primer cop en el minut de l'aresta rep el nombre de contraparts que el
    node tenia abans d'aquell minut més 1, de manera que el port mai no depèn del mateix minut.
    """
    node, contrapart = np.asarray(node, np.int64), np.asarray(contrapart, np.int64)
    minut, clau = np.asarray(minut, np.int64), np.asarray(clau, np.uint64)
    n = len(node)
    ordre = np.lexsort((clau, minut, contrapart, node))
    nou_grup = np.ones(n, bool)
    canvi_node = node[ordre][1:] != node[ordre][:-1]
    canvi_contrapart = contrapart[ordre][1:] != contrapart[ordre][:-1]
    nou_grup[1:] = np.logical_or(canvi_node, canvi_contrapart)
    primera = ordre[nou_grup]
    grup = np.cumsum(nou_grup) - 1
    parella = np.empty(n, np.int64)
    parella[ordre] = grup
    p_node, p_min, p_clau = node[primera], minut[primera], clau[primera]
    ordre_p = np.lexsort((p_clau, p_min, p_node))
    rang = np.empty(len(primera), np.int64)
    inici_node = np.searchsorted(p_node[ordre_p], p_node[ordre_p], side="left")
    rang[ordre_p] = np.arange(len(primera)) - inici_node + 1
    escala = int(minut.max()) + 2 if n else 2
    claus_p = np.sort(p_node * escala + p_min)
    abans = np.searchsorted(claus_p, node * escala + minut, side="left") - np.searchsorted(
        claus_p, node * escala, side="left"
    )
    nova = p_min[parella] == minut
    return np.where(nova, abans + 1, rang[parella])


def ports(origen, desti, minut, clau) -> tuple[np.ndarray, np.ndarray]:
    """Ports d'entrada (al destí, per origen) i de sortida (a l'origen, per destí)."""
    return ports_costat(desti, origen, minut, clau), ports_costat(origen, desti, minut, clau)


def ports_referencia(node, contrapart, minut, clau, i: int) -> int:
    """Mateixa definició per a una sola aresta, amb un recorregut directe (per a les proves)."""
    node, contrapart, minut = np.asarray(node), np.asarray(contrapart), np.asarray(minut)
    clau = np.asarray(clau)
    mateix = np.flatnonzero(node == node[i])
    primeres = {}
    for j in mateix[np.lexsort((clau[mateix], minut[mateix]))]:
        primeres.setdefault(int(contrapart[j]), (int(minut[j]), int(clau[j])))
    propia = primeres[int(contrapart[i])]
    if propia[0] == minut[i]:
        return sum(1 for v in primeres.values() if v[0] < minut[i]) + 1
    return sum(1 for v in primeres.values() if v < propia) + 1
