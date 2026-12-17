"""Bloc 8a: E6, l'E5 amb les adaptacions de Multi-GNN per a multigrafs dirigits.

Egressy et al. (2024) demostren que tres adaptacions fan que una GNN pugui distingir patrons de
blanqueig que una GNN estàndard no pot separar, i hi afegeixen l'actualització de les arestes:
  pas invers: cada compte rep missatges per les entrades i, amb uns altres pesos, per les sortides
        (els 10 veïns més recents en cada sentit). Sense això, un compte no veu els seus ventalls de
        sortida.
  identificadors de l'ego: cada node de l'arbre de càlcul porta dos indicadors, si és el compte
        d'origen o el de destí de la transacció avaluada. Així el model pot reconèixer els cicles
        que tornen a l'origen.
  numeració de ports: cada aresta porta el port de la contrapart al node que rep el missatge
        (l'ordre de primera aparició, graf_temporal.ports), que permet distingir veïns repetits
        d'una mateixa contrapart de veïns diferents.
  actualització de les arestes: després de la primera capa, la representació de cada aresta del
        primer nivell s'actualitza amb les dels seus dos extrems; la transacció avaluada també.

Es manté tota la resta de l'E5: el graf estricte [m - 24 h, m), el mostreig determinista, el grup 1
com a atributs de les arestes, la mitjana com a agregació i la mateixa pèrdua.

Ablacions (D23, Bloc 8c): cada una treu una sola adaptació i deixa les altres tres. «invers»
anul·la les màscares dels veïns de sortida (com a l'E5, el grau de sortida es manté com a atribut
del node), «ego» posa a zero els dos indicadors, «ports» posa a zero els ports de les arestes i de
la transacció avaluada i «actualitzacio» salta les dues actualitzacions d'arestes. El model té
sempre els mateixos paràmetres, de manera que la inicialització amb la mateixa llavor és idèntica a
la de l'E6.
"""

import functools
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from tfm_aml.models.gnn import Configuracio
from tfm_aml.models.graf_temporal import Graf, graus, veins_entrada, veins_sortida


@dataclass
class DadesMulti:
    """Atributs de les arestes per a l'E6: el grup 1 i els logaritmes dels dos ports.

    Una aresta veïna porta el grup 1, l'antiguitat i un port; la transacció avaluada, el grup 1 i
    els dos ports.
    """

    xa: torch.Tensor
    port_entrada: torch.Tensor
    port_sortida: torch.Tensor

    @staticmethod
    def de(xa: torch.Tensor, port_entrada: np.ndarray, port_sortida: np.ndarray) -> "DadesMulti":
        def escala(p):
            return torch.log1p(torch.as_tensor(p, dtype=torch.float32, device=xa.device)) / 5.0

        return DadesMulti(xa, escala(port_entrada), escala(port_sortida))

    @property
    def d_aresta(self) -> int:
        return self.xa.shape[1] + 2


# Lots


def atributs_node(g: Graf, nodes, talls, ego_u, ego_v, finestra: int) -> torch.Tensor:
    entrada, sortida = graus(g, nodes, talls, finestra)
    return torch.stack(
        [
            torch.log1p(entrada.float()) / 5.0,
            torch.log1p(sortida.float()) / 5.0,
            (nodes == ego_u).float(),
            (nodes == ego_v).float(),
        ],
        dim=-1,
    )


def atributs_veins(g: Graf, d: DadesMulti, arestes, sortida, talls, finestra: int):
    """Atributs, antiguitat i port (al node que rep el missatge) de cada aresta veïna."""
    valid = arestes >= 0
    index = arestes.clamp(min=0)
    antiguitat = (talls.unsqueeze(-1) - g.minut[index]).float() / finestra
    port = torch.where(sortida, d.port_sortida[index], d.port_entrada[index])
    x = torch.cat([d.xa[index], antiguitat.unsqueeze(-1), port.unsqueeze(-1)], dim=-1)
    return x * valid.unsqueeze(-1)


def veins_dos_sentits(g: Graf, nodes, talls, k: int, finestra: int):
    """Arestes d'entrada i de sortida (en aquest ordre), el veí de cada una i el sentit."""
    entrada, _ = veins_entrada(g, nodes, talls, k, finestra)
    sortida, _ = veins_sortida(g, nodes, talls, k, finestra)
    arestes = torch.cat([entrada, sortida], dim=-1)
    zero = torch.zeros_like(entrada)
    veins = torch.cat(
        [
            torch.where(entrada >= 0, g.origen[entrada.clamp(min=0)], zero),
            torch.where(sortida >= 0, g.desti[sortida.clamp(min=0)], zero),
        ],
        dim=-1,
    )
    es_sortida = torch.zeros(2 * k, dtype=torch.bool, device=g.dispositiu)
    es_sortida[k:] = True
    return arestes, veins, es_sortida.expand_as(arestes)


def lot_multi(g: Graf, d: DadesMulti, objectius: torch.Tensor, conf: Configuracio) -> dict:
    """Arbres de càlcul de dues capes en tots dos sentits, amb els identificadors de l'ego."""
    k1, k2 = conf.veins
    m, u, v = g.minut[objectius], g.origen[objectius], g.desti[objectius]
    arrels, talls = torch.cat([u, v]), torch.cat([m, m])
    ego_u, ego_v = torch.cat([u, u]), torch.cat([v, v])
    e1, x1, s1 = veins_dos_sentits(g, arrels, talls, k1, conf.finestra)
    v1 = e1 >= 0
    t1 = talls.unsqueeze(1).expand_as(e1)
    e2, x2, s2 = veins_dos_sentits(g, x1.reshape(-1), t1.reshape(-1), k2, conf.finestra)
    e2 = torch.where(v1.reshape(-1, 1), e2, torch.full_like(e2, -1)).reshape(*e1.shape, -1)
    x2, s2 = x2.reshape(e2.shape), s2.reshape(e2.shape)
    t2 = t1.unsqueeze(-1).expand_as(e2)
    eu1, ev1 = ego_u.unsqueeze(1).expand_as(e1), ego_v.unsqueeze(1).expand_as(e1)
    eu2, ev2 = eu1.unsqueeze(-1).expand_as(e2), ev1.unsqueeze(-1).expand_as(e2)
    objectiu = torch.cat(
        [d.xa[objectius], d.port_entrada[objectius, None], d.port_sortida[objectius, None]], -1
    )
    return {
        "n0": atributs_node(g, arrels, talls, ego_u, ego_v, conf.finestra),
        "n1": atributs_node(g, x1, t1, eu1, ev1, conf.finestra),
        "n2": atributs_node(g, x2, t2, eu2, ev2, conf.finestra),
        "a1": atributs_veins(g, d, e1, s1, talls, conf.finestra),
        "a2": atributs_veins(g, d, e2, s2, t1, conf.finestra),
        "m1": v1.float(),
        "m2": (e2 >= 0).float(),
        "objectiu": objectiu,
    }


# Model


class CapaMulti(nn.Module):
    """Capa amb missatges separats per a les entrades i les sortides (pas invers)."""

    def __init__(self, ocult: int, abandonament: float):
        super().__init__()
        self.entrada = nn.Linear(2 * ocult, ocult)
        self.sortida = nn.Linear(2 * ocult, ocult)
        self.propi = nn.Linear(ocult, ocult)
        self.norma = nn.LayerNorm(ocult)
        self.abandonament = nn.Dropout(abandonament)

    @staticmethod
    def mitjana(missatges, mascara):
        suma = (missatges * mascara.unsqueeze(-1)).sum(dim=-2)
        return suma / mascara.sum(dim=-1, keepdim=True).clamp(min=1.0)

    def forward(self, propi, veins, arestes, mascara):
        k = veins.shape[-2] // 2
        x = torch.cat([veins, arestes], dim=-1)
        m_entrada = torch.relu(self.entrada(x[..., :k, :]))
        m_sortida = torch.relu(self.sortida(x[..., k:, :]))
        agregat = self.mitjana(m_entrada, mascara[..., :k]) + self.mitjana(
            m_sortida, mascara[..., k:]
        )
        return self.abandonament(torch.relu(self.norma(self.propi(propi) + agregat)))


ABLACIONS = ("invers", "ego", "ports", "actualitzacio")


def aplica_ablacio(b: dict, ablacio: str) -> dict:
    """Treu una adaptació d'un lot de l'E6 (vegeu el docstring del mòdul)."""
    if ablacio == "invers":
        k1, k2 = b["m1"].shape[-1] // 2, b["m2"].shape[-1] // 2
        b["m1"] = torch.cat([b["m1"][..., :k1], torch.zeros_like(b["m1"][..., k1:])], -1)
        b["m2"] = torch.cat([b["m2"][..., :k2], torch.zeros_like(b["m2"][..., k2:])], -1)
    elif ablacio == "ego":
        for clau in ("n0", "n1", "n2"):
            b[clau] = torch.cat([b[clau][..., :2], torch.zeros_like(b[clau][..., 2:])], -1)
    elif ablacio == "ports":
        for clau in ("a1", "a2"):
            b[clau] = torch.cat([b[clau][..., :-1], torch.zeros_like(b[clau][..., -1:])], -1)
        o = b["objectiu"]
        b["objectiu"] = torch.cat([o[..., :-2], torch.zeros_like(o[..., -2:])], -1)
    elif ablacio != "actualitzacio":
        raise ValueError(f"Ablació desconeguda: {ablacio}")
    return b


def lot_ablacio(ablacio: str, g: Graf, d: DadesMulti, objectius, conf: Configuracio) -> dict:
    return aplica_ablacio(lot_multi(g, d, objectius, conf), ablacio)


class MultiAresta(nn.Module):
    def __init__(self, d_aresta: int, ocult: int, abandonament: float):
        super().__init__()
        self.actualitza_arestes = True
        self.node = nn.Linear(4, ocult)
        self.aresta = nn.Linear(d_aresta, ocult)
        self.objectiu = nn.Linear(d_aresta, ocult)
        self.capa1 = CapaMulti(ocult, abandonament)
        self.capa2 = CapaMulti(ocult, abandonament)
        self.actualitza = nn.Linear(3 * ocult, ocult)
        self.actualitza_objectiu = nn.Linear(3 * ocult, ocult)
        self.classificador = nn.Sequential(
            nn.Linear(3 * ocult, ocult),
            nn.ReLU(),
            nn.Dropout(abandonament),
            nn.Linear(ocult, 1),
        )

    def forward(self, b: dict) -> torch.Tensor:
        h0, h1, h2 = (torch.relu(self.node(b[k])) for k in ("n0", "n1", "n2"))
        a1, a2 = torch.relu(self.aresta(b["a1"])), torch.relu(self.aresta(b["a2"]))
        ocult, k2 = h0.shape[-1], b["m2"].shape[-1]
        h1_veins = self.capa1(
            h1.reshape(-1, ocult),
            h2.reshape(-1, k2, ocult),
            a2.reshape(-1, k2, ocult),
            b["m2"].reshape(-1, k2),
        ).reshape(h1.shape)
        h1_arrels = self.capa1(h0, h1, a1, b["m1"])
        if self.actualitza_arestes:
            propi = h1_arrels.unsqueeze(1).expand_as(h1_veins)
            a1 = a1 + torch.relu(self.actualitza(torch.cat([propi, h1_veins, a1], dim=-1)))
        h2_arrels = self.capa2(h1_arrels, h1_veins, a1, b["m1"])
        n = b["objectiu"].shape[0]
        hu, hv = h2_arrels[:n], h2_arrels[n:]
        t = torch.relu(self.objectiu(b["objectiu"]))
        if self.actualitza_arestes:
            t = t + torch.relu(self.actualitza_objectiu(torch.cat([hu, hv, t], dim=-1)))
        return self.classificador(torch.cat([hu, hv, t], dim=-1)).squeeze(-1)


def fabrica_e6(d: DadesMulti, conf: Configuracio, llavor: int, dispositiu) -> nn.Module:
    torch.manual_seed(llavor)
    return MultiAresta(d.d_aresta, conf.ocult, conf.abandonament).to(dispositiu)


def fabrica_ablacio(ablacio: str, d: DadesMulti, conf: Configuracio, llavor: int, dispositiu):
    model = fabrica_e6(d, conf, llavor, dispositiu)
    model.actualitza_arestes = ablacio != "actualitzacio"
    return model


def arquitectura_ablacio(ablacio: str):
    from tfm_aml.models.gnn import Arquitectura

    if ablacio not in ABLACIONS:
        raise ValueError(f"Ablació desconeguda: {ablacio}")
    return Arquitectura(
        functools.partial(lot_ablacio, ablacio),
        functools.partial(fabrica_ablacio, ablacio),
        lot_puntuacio=2048,
    )
