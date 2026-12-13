"""Bloc 3b: mètriques del protocol sobre un plec de prova.

Convencions del protocol congelat:

1. L'AP es calcula amb empats, com scikit-learn, i s'estandarditza a la prevalença de
   referència pi_ref (Siblini et al., 2020).
2. El pressupost de b alertes al dia en una finestra de d dies és t = ceil(b · d) alertes: una
   capacitat fixa que no depèn del nombre de files (D6). Si el tall cau dins d'un grup d'empat, es
   reparteix el crèdit dels positius del grup en proporció (esperança analítica, sense atzar).
3. Els llindars es fixen només amb la validació i s'apliquen a la prova amb la regla
   puntuació >= llindar.
4. Tot admet pesos de remostreig (multiplicitats per clúster) per al bootstrap.
"""

import math
from typing import Optional

import numpy as np

ALERTES_REFERENCIA = 240.0
PRESSUPOSTOS = (240, 500, 1000, 2000)
RAONS_COST = (10, 50, 100, 500)
PRESSUPOSTOS_TIPUS = (240, 1000)


def finals_grups(ordenades: np.ndarray) -> np.ndarray:
    """Índex de l'última fila de cada grup d'empat d'un vector ordenat."""
    return np.r_[np.flatnonzero(ordenades[1:] != ordenades[:-1]), len(ordenades) - 1]


def n_alertes(dies: float, pressupost: float, files: float) -> float:
    """Alertes d'un pressupost diari en una finestra de «dies» dies (entre 1 i «files»)."""
    t = math.ceil(pressupost * dies - 1e-9)
    return float(min(max(t, 1), files))


def ap_ponderada(encerts: np.ndarray, falsos: np.ndarray, c: float) -> float:
    denominador = encerts + c * falsos
    precisio = np.divide(encerts, denominador, out=np.zeros_like(encerts), where=denominador > 0)
    return float(np.sum(np.diff(encerts / encerts[-1], prepend=0.0) * precisio))


class Puntuacions:
    """Puntuacions d'un plec ordenades una sola vegada; estadistics() admet pesos de bootstrap."""

    def __init__(self, s, y, amb_intent=None, tipologia=None, cl=None, noms_tipologies=()):
        s = np.asarray(s, dtype=np.float64)
        ordre = np.argsort(-s, kind="stable")
        self.n = len(s)
        self.s = s[ordre]
        self.negatives = -self.s
        self.y = np.asarray(y)[ordre].astype(np.float64)
        self.amb_intent = (
            np.ones(self.n, dtype=bool) if amb_intent is None else np.asarray(amb_intent)[ordre]
        )
        self.tipologia = (
            np.full(self.n, -1, dtype=np.int16)
            if tipologia is None
            else np.asarray(tipologia)[ordre]
        )
        self.cl = None if cl is None else np.asarray(cl)[ordre]
        self.noms_tipologies = list(noms_tipologies)
        self.finals = finals_grups(self.s)
        self.grup = np.repeat(np.arange(len(self.finals)), np.diff(self.finals, prepend=-1))
        self.positius = np.flatnonzero(self.y == 1)
        self.grup_positius = self.grup[self.positius]
        self.positius_amb_intent = self.amb_intent[self.positius]
        self.tipologia_positius = self.tipologia[self.positius]

    def estadistics(
        self,
        comptes: Optional[np.ndarray] = None,
        pi_ref: Optional[float] = None,
        dies: Optional[float] = None,
        llindars: Optional[dict] = None,
        pressupostos=PRESSUPOSTOS,
        raons=RAONS_COST,
    ) -> dict:
        """Totes les mètriques del plec; «comptes» són les multiplicitats d'un bootstrap."""
        pesos = np.ones(self.n) if comptes is None else comptes[self.cl]
        acumulat = np.cumsum(pesos)
        encerts = np.cumsum(pesos * self.y)
        total, positius = float(acumulat[-1]), float(encerts[-1])
        if positius <= 0.0 or positius >= total:
            raise ValueError("Cal almenys un positiu i un negatiu.")
        prevalenca = positius / total
        acumulat_grup, encerts_grup = acumulat[self.finals], encerts[self.finals]
        falsos_grup = acumulat_grup - encerts_grup
        resultat = {"n": total, "positius": positius, "prevalenca": prevalenca}
        resultat["ap"] = ap_ponderada(encerts_grup, falsos_grup, 1.0)
        resultat["lift"] = resultat["ap"] / prevalenca
        if pi_ref is not None:
            c = ((1.0 - pi_ref) / pi_ref) * (positius / (total - positius))
            resultat["ap_std"] = ap_ponderada(encerts_grup, falsos_grup, c)
        if dies is not None:
            self.pressupost(
                resultat, pesos, acumulat_grup, positius, prevalenca, dies, pressupostos, raons
            )
        if llindars is not None and dies is not None:
            self.amb_llindars(resultat, acumulat, encerts, positius, dies, llindars, raons)
        return resultat

    def credit_positius(self, pesos, acumulat_grup, t: float) -> np.ndarray:
        """Crèdit de cada positiu amb t alertes: 1, 0 o la fracció del seu grup d'empat."""
        inici_grup = np.r_[0.0, acumulat_grup[:-1]]
        alt, baix = acumulat_grup[self.grup_positius], inici_grup[self.grup_positius]
        amplada = alt - baix
        fraccio = np.clip(
            np.divide(t - baix, amplada, out=np.zeros_like(amplada), where=amplada > 0), 0.0, 1.0
        )
        return pesos[self.positius] * fraccio

    def recall_per_tipus(self, resultat, b, credit, pesos_positius) -> None:
        for nom, mascara in (
            ("amb_intent", self.positius_amb_intent),
            ("sense_intent", ~self.positius_amb_intent),
        ):
            n = float(pesos_positius[mascara].sum())
            resultat[f"recall{b}_{nom}"] = (
                float(credit[mascara].sum()) / n if n > 0 else float("nan")
            )
        for i, nom in enumerate(self.noms_tipologies):
            n = resultat[f"positius_tipologia_{nom}"]
            mascara = self.tipologia_positius == i
            resultat[f"recall{b}_tipologia_{nom}"] = (
                float(credit[mascara].sum()) / n if n > 0 else float("nan")
            )

    def pressupost(
        self, resultat, pesos, acumulat_grup, positius, prevalenca, dies, pressupostos, raons
    ):
        pesos_positius = pesos[self.positius]
        resultat["positius_amb_intent"] = float(pesos_positius[self.positius_amb_intent].sum())
        resultat["positius_sense_intent"] = float(pesos_positius[~self.positius_amb_intent].sum())
        for i, nom in enumerate(self.noms_tipologies):
            resultat[f"positius_tipologia_{nom}"] = float(
                pesos_positius[self.tipologia_positius == i].sum()
            )
        for b in pressupostos:
            t = n_alertes(dies, b, resultat["n"])
            credit = self.credit_positius(pesos, acumulat_grup, t)
            encerts = float(credit.sum())
            recall = encerts / positius
            resultat[f"k{b}"] = t
            resultat[f"precisio{b}"] = encerts / t
            resultat[f"recall{b}"] = recall
            resultat[f"recall_normalitzat{b}"] = recall / min(1.0, t / positius)
            resultat[f"lift{b}"] = (encerts / t) / prevalenca
            if b in PRESSUPOSTOS_TIPUS:
                self.recall_per_tipus(resultat, b, credit, pesos_positius)
            if b == int(ALERTES_REFERENCIA):
                for r in raons:
                    resultat[f"cost_capacitat_r{r}"] = (
                        r * (positius - encerts) + (t - encerts)
                    ) / (r * positius)

    def amb_llindars(self, resultat, acumulat, encerts_acumulats, positius, dies, llindars, raons):
        def alertes_i_encerts(llindar: float) -> tuple[float, float]:
            m = int(np.searchsorted(self.negatives, -llindar, side="right"))
            return (
                (0.0, 0.0) if m == 0 else (float(acumulat[m - 1]), float(encerts_acumulats[m - 1]))
            )

        for r in raons:
            alertes, encerts = alertes_i_encerts(llindars[f"r{r}"])
            cost = r * (positius - encerts) + (alertes - encerts)
            resultat[f"cost_r{r}"] = cost / dies
            resultat[f"cost_relatiu_r{r}"] = cost / (r * positius)
            resultat[f"alertes_dia_r{r}"] = alertes / dies
            resultat[f"precisio_r{r}"] = encerts / alertes if alertes > 0 else float("nan")
            resultat[f"recall_r{r}"] = encerts / positius
        alertes, encerts = alertes_i_encerts(llindars["k240"])
        resultat["llindar_capacitat_alertes_dia"] = alertes / dies
        resultat["llindar_capacitat_precisio"] = encerts / alertes if alertes > 0 else float("nan")
        resultat["llindar_capacitat_recall"] = encerts / positius


# Agregació entre plecs


def clau_pes_micro(clau: str) -> Optional[str]:
    """Recompte que pondera una mètrica de recall per tipus (agregació micro), o None."""
    if not clau.startswith("recall"):
        return None
    if clau.endswith("_sense_intent"):
        return "positius_sense_intent"
    if clau.endswith("_amb_intent"):
        return "positius_amb_intent"
    if "_tipologia_" in clau:
        return "positius_tipologia_" + clau.split("_tipologia_", 1)[1]
    return None


def es_recompte(clau: str) -> bool:
    return (
        clau in ("n", "positius")
        or clau.startswith("positius_")
        or (clau[0] == "k" and clau[1:].isdigit())
    )


def agrega(per_plec: list[dict]) -> dict:
    """Combina els plecs: suma dels recomptes, mitjana entre plecs (macro) de la resta i mitjana
    ponderada pels positius (micro) del recall per tipus i per tipologia."""
    resultat = {}
    for clau in per_plec[0]:
        valors = np.array([p[clau] for p in per_plec], dtype=float)
        if es_recompte(clau):
            resultat[clau] = float(valors.sum())
            continue
        clau_pes = clau_pes_micro(clau)
        if clau_pes is None:
            resultat[clau] = (
                float(np.nanmean(valors)) if np.isfinite(valors).any() else float("nan")
            )
            continue
        pesos = np.array([p[clau_pes] for p in per_plec], dtype=float)
        valid = np.isfinite(valors) & (pesos > 0)
        resultat[clau] = (
            float(np.sum(valors[valid] * pesos[valid]) / pesos[valid].sum())
            if valid.any()
            else float("nan")
        )
    resultat["prevalenca"] = resultat["positius"] / resultat["n"]
    return resultat


# Llindars


def llindar_cost(s, y, rao: float) -> float:
    """Llindar que minimitza rao · FN + FP a la validació (regla s >= llindar). Si el millor és
    no alertar, retorna infinit; en cas d'empat de cost, tria el llindar més alt."""
    s = np.asarray(s, dtype=np.float64)
    ordre = np.argsort(-s, kind="stable")
    ordenades, yy = s[ordre], np.asarray(y)[ordre].astype(np.float64)
    finals = finals_grups(ordenades)
    encerts = np.cumsum(yy)[finals]
    alertes = finals + 1.0
    positius = float(yy.sum())
    cost = np.r_[rao * positius, rao * (positius - encerts) + (alertes - encerts)]
    j = int(np.argmin(cost))
    return float("inf") if j == 0 else float(ordenades[finals[j - 1]])


def llindar_pressupost(s, dies: float, pressupost: float = 240) -> float:
    """Llindar de validació que dona el pressupost diari sobre la pròpia validació."""
    s = np.asarray(s, dtype=np.float64)
    k = int(n_alertes(dies, pressupost, len(s)))
    return float(np.sort(s)[::-1][k - 1])


def ajusta_llindars(s_validacio, y_validacio, dies_validacio: float, raons=RAONS_COST) -> dict:
    """Tots els llindars del protocol, calculats només amb la validació."""
    llindars = {f"r{r}": llindar_cost(s_validacio, y_validacio, r) for r in raons}
    llindars["k240"] = llindar_pressupost(s_validacio, dies_validacio, 240)
    return llindars


def llindars_a_json(llindars: dict) -> dict:
    return {k: (None if math.isinf(v) else v) for k, v in llindars.items()}


def llindars_de_json(dades: dict) -> dict:
    return {k: (float("inf") if v is None else float(v)) for k, v in dades.items()}
