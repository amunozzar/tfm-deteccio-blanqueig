"""Bloc 7a: GNN de classificació d'arestes sobre el graf temporal estricte (E5).

E5 és un GraphSAGE de dues capes amb agregació per la mitjana (Hamilton et al., 2017), en què el
missatge de cada veí inclou els atributs de l'aresta que el porta i la seva antiguitat dins de la
finestra, com fan les variants amb atributs d'aresta (Hu et al., 2020). El pas de missatges
segueix el sentit de les transaccions: cada compte rep missatges de les arestes d'entrada. El pas
invers, els identificadors de l'ego i la numeració de ports són les adaptacions de Multi-GNN
(Egressy et al., 2024), que corresponen a l'E6.

Entrades:
  node: logaritme dels graus d'entrada i de sortida a la finestra anterior al tall (els comptes no
        tenen cap altre atribut, i la mitjana sola no veu quants veïns hi ha).
  aresta: les variables del grup 1 (les de l'E1 i l'E2), amb les numèriques estandarditzades i els
        codis de format i de moneda en indicadors, ajustat tot amb les files d'entrenament del plec.
  objectiu: el classificador rep les representacions dels dos comptes i els atributs de la mateixa
        transacció.

La pèrdua és l'entropia creuada binària amb un pes w per a les il·lícites (pos_weight), que és un
hiperparàmetre de la graella (D21).
"""

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from tfm_aml.models.graf_temporal import FINESTRA_MINUTS, Graf, graus, veins_entrada


@dataclass
class Configuracio:
    ocult: int = 64
    taxa: float = 1e-3
    abandonament: float = 0.0
    pes_positius: float = 1.0
    veins: tuple = (10, 10)
    lot: int = 2048
    maxim_epoques: int = 8
    paciencia: int = 2
    finestra: int = FINESTRA_MINUTS


# Lots


def atributs_node(g: Graf, nodes, talls, finestra: int) -> torch.Tensor:
    entrada, sortida = graus(g, nodes, talls, finestra)
    return torch.stack([torch.log1p(entrada.float()), torch.log1p(sortida.float())], dim=-1) / 5.0


def atributs_veins(g: Graf, xa: torch.Tensor, arestes, talls, finestra: int) -> torch.Tensor:
    """Atributs de cada aresta veïna i la seva antiguitat relativa (0 a 1) respecte del tall."""
    valid = arestes >= 0
    index = arestes.clamp(min=0)
    antiguitat = (talls.unsqueeze(-1) - g.minut[index]).float() / finestra
    x = torch.cat([xa[index], antiguitat.unsqueeze(-1)], dim=-1)
    return x * valid.unsqueeze(-1)


def lot(g: Graf, xa: torch.Tensor, objectius: torch.Tensor, conf: Configuracio) -> dict:
    """Arbres de càlcul de dues capes dels dos comptes de cada transacció objectiu."""
    k1, k2 = conf.veins
    m = g.minut[objectius]
    arrels = torch.cat([g.origen[objectius], g.desti[objectius]])
    talls = torch.cat([m, m])
    e1, _ = veins_entrada(g, arrels, talls, k1, conf.finestra)
    v1 = e1 >= 0
    x1 = torch.where(v1, g.origen[e1.clamp(min=0)], torch.zeros_like(e1))
    t1 = talls.unsqueeze(1).expand(-1, k1)
    e2, _ = veins_entrada(g, x1.reshape(-1), t1.reshape(-1), k2, conf.finestra)
    e2 = torch.where(v1.reshape(-1, 1), e2, torch.full_like(e2, -1)).reshape(-1, k1, k2)
    x2 = torch.where(e2 >= 0, g.origen[e2.clamp(min=0)], torch.zeros_like(e2))
    t2 = t1.unsqueeze(-1).expand(-1, -1, k2)
    return {
        "n0": atributs_node(g, arrels, talls, conf.finestra),
        "n1": atributs_node(g, x1, t1, conf.finestra),
        "n2": atributs_node(g, x2, t2, conf.finestra),
        "a1": atributs_veins(g, xa, e1, talls, conf.finestra),
        "a2": atributs_veins(g, xa, e2, t1, conf.finestra),
        "m1": v1.float(),
        "m2": (e2 >= 0).float(),
        "objectiu": xa[objectius],
    }


# Model


class Capa(nn.Module):
    """Una capa GraphSAGE amb mitjana de missatges que inclouen els atributs de l'aresta."""

    def __init__(self, ocult: int, d_aresta: int, abandonament: float):
        super().__init__()
        self.missatge = nn.Linear(ocult + d_aresta + 1, ocult)
        self.propi = nn.Linear(ocult, ocult)
        self.norma = nn.LayerNorm(ocult)
        self.abandonament = nn.Dropout(abandonament)

    def forward(self, propi, veins, arestes, mascara):
        missatges = torch.relu(self.missatge(torch.cat([veins, arestes], dim=-1)))
        suma = (missatges * mascara.unsqueeze(-1)).sum(dim=-2)
        mitjana = suma / mascara.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return self.abandonament(torch.relu(self.norma(self.propi(propi) + mitjana)))


class SageAresta(nn.Module):
    def __init__(self, d_aresta: int, ocult: int, abandonament: float):
        super().__init__()
        self.entrada = nn.Linear(2, ocult)
        self.capa1 = Capa(ocult, d_aresta, abandonament)
        self.capa2 = Capa(ocult, d_aresta, abandonament)
        self.classificador = nn.Sequential(
            nn.Linear(2 * ocult + d_aresta, ocult),
            nn.ReLU(),
            nn.Dropout(abandonament),
            nn.Linear(ocult, 1),
        )

    def forward(self, b: dict) -> torch.Tensor:
        h0, h1, h2 = (torch.relu(self.entrada(b[k])) for k in ("n0", "n1", "n2"))
        k1, k2 = b["m2"].shape[1], b["m2"].shape[2]
        ocult = h0.shape[-1]
        h1_veins = self.capa1(
            h1.reshape(-1, ocult),
            h2.reshape(-1, k2, ocult),
            b["a2"].reshape(-1, k2, b["a2"].shape[-1]),
            b["m2"].reshape(-1, k2),
        ).reshape(-1, k1, ocult)
        h1_arrels = self.capa1(h0, h1, b["a1"], b["m1"])
        h2_arrels = self.capa2(h1_arrels, h1_veins, b["a1"], b["m1"])
        n = b["objectiu"].shape[0]
        entrada = torch.cat([h2_arrels[:n], h2_arrels[n:], b["objectiu"]], dim=-1)
        return self.classificador(entrada).squeeze(-1)


def bytes_model(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


# Entrenament i puntuació


def prepara_determinisme() -> None:
    """Algorismes deterministes on n'hi ha (les cerques i els recolliments ho són de per si)."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


@dataclass
class Arquitectura:
    """Com es construeixen els lots i el model. Per defecte, l'E5; l'E6 (Bloc 8) en dona una altra.

    fes_lot(g, dades, objectius, conf) i fabrica(dades, conf, llavor, dispositiu); dades és el que
    cada arquitectura necessita de les arestes (a l'E5, la matriu d'atributs).
    """

    fes_lot: Callable
    fabrica: Callable
    lot_puntuacio: int = 4096


def fabrica_e5(xa, conf: Configuracio, llavor: int, dispositiu) -> nn.Module:
    return nou_model(xa.shape[1], conf, llavor, dispositiu)


@torch.no_grad()
def puntua(
    model,
    g: Graf,
    xa,
    index: np.ndarray,
    conf: Configuracio,
    lot_puntuacio=4096,
    arq: Optional[Arquitectura] = None,
):
    """Probabilitats d'il·lícit de les arestes demanades (en l'ordre donat)."""
    fes_lot = arq.fes_lot if arq else lot
    lot_puntuacio = arq.lot_puntuacio if arq else lot_puntuacio
    model.eval()
    sortides = []
    objectius = torch.as_tensor(index, dtype=torch.int64, device=g.dispositiu)
    for inici in range(0, len(objectius), lot_puntuacio):
        b = fes_lot(g, xa, objectius[inici : inici + lot_puntuacio], conf)
        sortides.append(torch.sigmoid(model(b)).float().cpu())
    if not sortides:
        return np.zeros(0, dtype=np.float32)
    return torch.cat(sortides).numpy().astype(np.float32)


def epoca(model, opt, perdua, g, xa, y, index, conf, generador, fes_lot=None) -> float:
    fes_lot = fes_lot or lot
    model.train()
    ordre = index[torch.randperm(len(index), generator=generador).numpy()]
    objectius = torch.as_tensor(ordre, dtype=torch.int64, device=g.dispositiu)
    etiquetes = torch.as_tensor(y[ordre], dtype=torch.float32, device=g.dispositiu)
    total, passos = 0.0, 0
    for inici in range(0, len(objectius), conf.lot):
        b = fes_lot(g, xa, objectius[inici : inici + conf.lot], conf)
        valor = perdua(model(b), etiquetes[inici : inici + conf.lot])
        opt.zero_grad(set_to_none=True)
        valor.backward()
        opt.step()
        total, passos = total + float(valor.detach()), passos + 1
    return total / max(passos, 1)


def nou_model(d_aresta: int, conf: Configuracio, llavor: int, dispositiu) -> nn.Module:
    torch.manual_seed(llavor)
    return SageAresta(d_aresta, conf.ocult, conf.abandonament).to(dispositiu)


def entrena(
    g: Graf,
    xa: torch.Tensor,
    y: np.ndarray,
    index_e: np.ndarray,
    index_v: np.ndarray,
    conf: Configuracio,
    llavor: int,
    avis: Optional[Callable[[str], None]] = None,
    arq: Optional[Arquitectura] = None,
) -> dict:
    """Entrena amb parada anticipada per l'AP de validació i retorna el millor estat."""
    arq = arq or Arquitectura(lot, fabrica_e5)
    model = arq.fabrica(xa, conf, llavor, g.dispositiu)
    opt = torch.optim.Adam(model.parameters(), lr=conf.taxa)
    pes = torch.tensor(conf.pes_positius, device=g.dispositiu)
    perdua = nn.BCEWithLogitsLoss(pos_weight=pes)
    generador = torch.Generator().manual_seed(llavor)
    millor = {"ap": -math.inf, "epoca": 0, "estat": None, "s_validacio": None}
    historial, inici = [], time.perf_counter()
    for e in range(1, conf.maxim_epoques + 1):
        inici_epoca = time.perf_counter()
        p = epoca(model, opt, perdua, g, xa, y, index_e, conf, generador, arq.fes_lot)
        s_v = puntua(model, g, xa, index_v, conf, arq=arq)
        ap = float(average_precision_score(y[index_v], s_v))
        segons = time.perf_counter() - inici_epoca
        historial.append({"epoca": e, "perdua": p, "ap_validacio": ap, "segons": segons})
        if avis:
            avis(
                f"      època {e}: pèrdua {p:.5f}, AP de validació {ap:.4f}, {segons:.0f} s "
                f"({time.strftime('%H:%M')})"
            )
        if ap > millor["ap"]:
            estat = copy.deepcopy(model.state_dict())
            millor = {"ap": ap, "epoca": e, "estat": estat, "s_validacio": s_v}
        elif e - millor["epoca"] >= conf.paciencia:
            break
    model.load_state_dict(millor["estat"])
    return {
        "model": model,
        "ap_validacio": millor["ap"],
        "epoca": millor["epoca"],
        "s_validacio": millor["s_validacio"],
        "historial": historial,
        "segons": time.perf_counter() - inici,
    }
