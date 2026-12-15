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
