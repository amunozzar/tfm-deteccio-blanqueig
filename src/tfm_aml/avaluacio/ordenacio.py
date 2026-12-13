"""Bloc 3a: mètriques d'ordenació de l'experiment d'ablació i clústers del bootstrap.

L'AP es calcula amb empats com scikit-learn (Pedregosa et al., 2011): les puntuacions iguals
formen un sol llindar. L'AP estandarditzada corregeix la dependència de la prevalença i
l'expressa com si la prevalença fos la de referència (Siblini et al., 2020). Aquí el pressupost
d'alertes encara és proporcional al nombre de files, com al Bloc 4 antic; el protocol del
Bloc 3b el canvia per una capacitat fixa per dia (D6).
"""

from typing import Optional

import numpy as np

from tfm_aml.avaluacio.context import ALERTES_DIA, Context

PRESSUPOSTOS = (240, 500, 1000, 2000)
PRESSUPOSTOS_TIPUS = (240, 1000)
DESPLACAMENT_SENSE_INTENT = 10**8  # clústers dels positius sense intent
DESPLACAMENT_NEGATIUS = 10**9  # clústers dels negatius (blocs d'una hora)


class Ordenacio:
    """Puntuacions ordenades una sola vegada; AP amb empats, amb pesos i estandarditzada."""

    def __init__(self, s: np.ndarray, y: np.ndarray, cl: Optional[np.ndarray] = None):
        ordre = np.argsort(-s, kind="stable")
        self.ordre = ordre
        ordenades = s[ordre]
        self.y = y[ordre].astype(np.float64)
        self.darrers = np.r_[np.flatnonzero(ordenades[1:] != ordenades[:-1]), len(ordenades) - 1]
        self.cl = None if cl is None else cl[ordre]

    def encerts_i_falsos(self, pesos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        encerts = np.cumsum(pesos * self.y)[self.darrers]
        falsos = np.cumsum(pesos * (1.0 - self.y))[self.darrers]
        return encerts, falsos

    @staticmethod
    def ap_ponderada(encerts: np.ndarray, falsos: np.ndarray, c: float) -> float:
        denominador = encerts + c * falsos
        precisio = np.divide(
            encerts, denominador, out=np.zeros_like(encerts), where=denominador > 0
        )
        return float(np.sum(np.diff(encerts / encerts[-1], prepend=0.0) * precisio))

    def ap(self, pi_ref: Optional[float] = None) -> float:
        encerts, falsos = self.encerts_i_falsos(np.ones_like(self.y))
        c = 1.0 if pi_ref is None else ((1.0 - pi_ref) / pi_ref) * (encerts[-1] / falsos[-1])
        return self.ap_ponderada(encerts, falsos, c)

    def ap_parella(self, comptes: np.ndarray, pi_ref: float) -> tuple[float, float]:
        """AP crua i estandarditzada amb els pesos d'una rèplica de bootstrap per clústers."""
        encerts, falsos = self.encerts_i_falsos(comptes[self.cl])
        if encerts[-1] <= 0 or falsos[-1] <= 0:
            return float("nan"), float("nan")
        c = ((1.0 - pi_ref) / pi_ref) * (encerts[-1] / falsos[-1])
        return self.ap_ponderada(encerts, falsos, 1.0), self.ap_ponderada(encerts, falsos, c)


def metriques_pressupost(
    prefix, ordenacio, n, p, alertes_per_fila, amb_intent, sense_intent, pressupostos
):
    """Precisió, recall i recall normalitzat amb k = ceil(taxa per fila · n) alertes."""
    resultat = {}
    for b in pressupostos:
        k = int(np.ceil(alertes_per_fila * (b / ALERTES_DIA) * n))
        k = max(1, min(k, n))
        primeres = ordenacio.ordre[:k]
        encerts = float(ordenacio.y[:k].sum())
        resultat[f"{prefix}_k{b}"] = k
        resultat[f"{prefix}_precisio{b}"] = encerts / k
        resultat[f"{prefix}_recall{b}"] = encerts / p
        resultat[f"{prefix}_recall_normalitzat{b}"] = (encerts / p) / min(1.0, k / p)
        if b in PRESSUPOSTOS_TIPUS:
            n_amb, n_sense = float(amb_intent.sum()), float(sense_intent.sum())
            resultat[f"{prefix}_recall{b}_amb_intent"] = (
                float(amb_intent[primeres].sum()) / n_amb if n_amb > 0 else float("nan")
            )
            resultat[f"{prefix}_recall{b}_sense_intent"] = (
                float(sense_intent[primeres].sum()) / n_sense if n_sense > 0 else float("nan")
            )
    return resultat


def metriques_bloc(
    prefix: str,
    s: np.ndarray,
    y: np.ndarray,
    ach: np.ndarray,
    amb_intent: np.ndarray,
    alertes_per_fila: float,
    pi_ref: Optional[float] = None,
    pi_ref_ach: Optional[float] = None,
    pressupostos=PRESSUPOSTOS,
) -> dict:
    """Mètriques d'un bloc de puntuacions: AP, lift, pressupostos i AP només amb l'ACH."""
    ordenacio = Ordenacio(s, y)
    n, p = len(y), float(y.sum())
    ap = ordenacio.ap()
    positius_amb = amb_intent & (y == 1)
    positius_sense = (~amb_intent) & (y == 1)
    resultat = {
        f"{prefix}_n": int(n),
        f"{prefix}_positius": int(p),
        f"{prefix}_prevalenca": p / n,
        f"{prefix}_positius_amb_intent": int(positius_amb.sum()),
        f"{prefix}_ap": ap,
        f"{prefix}_lift": ap / (p / n),
    }
    resultat.update(
        metriques_pressupost(
            prefix, ordenacio, n, p, alertes_per_fila, positius_amb, positius_sense, pressupostos
        )
    )
    if pi_ref is not None:
        resultat[f"{prefix}_ap_std"] = ordenacio.ap(pi_ref)
    nomes_ach = Ordenacio(s[ach], y[ach])
    resultat[f"{prefix}_ap_ach"] = nomes_ach.ap()
    if pi_ref_ach is not None:
        resultat[f"{prefix}_ap_std_ach"] = nomes_ach.ap(pi_ref_ach)
    return resultat


def clusters(
    index: np.ndarray, ctx: Context, hores_bloc: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Clúster de cada fila: l'intent dels positius (o la fila si no en tenen) i el bloc d'hores
    dels negatius. Retorna el clúster de cada fila i si cada clúster és de positius."""
    y, intent = ctx.y[index], ctx.intent[index]
    n = len(index)
    blocs = np.floor(ctx.hores[index] / hores_bloc).astype(np.int64)
    clau = np.where(
        y == 1,
        np.where(intent >= 0, intent, DESPLACAMENT_SENSE_INTENT + np.arange(n)),
        DESPLACAMENT_NEGATIUS + blocs,
    )
    unics, cl = np.unique(clau, return_inverse=True)
    return cl.reshape(-1).astype(np.int32), (unics < DESPLACAMENT_NEGATIUS)


def comptes_clusters(rng: np.random.Generator, es_positiu: np.ndarray) -> np.ndarray:
    """Multiplicitats d'un remostreig estratificat de clústers (positius i negatius per separat)."""
    comptes = np.zeros(len(es_positiu))
    for valor in (True, False):
        ids = np.flatnonzero(es_positiu == valor)
        extrets = rng.integers(0, len(ids), len(ids))
        comptes[ids] += np.bincount(extrets, minlength=len(ids))
    return comptes
