"""Bloc 3b: bootstrap per clústers del protocol (D1).

Unitats de remostreig: per als positius, l'intent de blanqueig (un positiu sense intent és un
clúster propi); per als negatius, blocs consecutius d'una hora. El remostreig és estratificat
(positius i negatius per separat) i aparellat entre models: la mateixa extracció s'aplica a tots
els models i a tots els plecs. Els identificadors són globals, de manera que un intent que
travessa dos plecs rep la mateixa multiplicitat. Els intervals són percentils (Efron i
Tibshirani, 1993) i condicionen als models entrenats i als llindars fixats.
"""

import warnings
from collections.abc import Callable

import numpy as np

from tfm_aml.avaluacio.context import Context
from tfm_aml.avaluacio.metriques import agrega
from tfm_aml.avaluacio.ordenacio import clusters, comptes_clusters


def clusters_plecs(index_plecs: list[np.ndarray], ctx: Context, hores_bloc: float = 1.0):
    """Clústers globals sobre la unió dels plecs de prova; un vector per plec."""
    tots = np.concatenate(index_plecs)
    cl, es_positiu = clusters(tots, ctx, hores_bloc)
    talls = np.cumsum([len(i) for i in index_plecs])[:-1]
    return np.split(cl, talls), es_positiu


def taula_punts(noms: list[str], plecs: int, estadistic: Callable) -> tuple[list[str], dict]:
    """Estimacions puntuals: {nom: matriu (plecs i agregat, claus)} i la llista de claus."""
    resultat, claus = {}, None
    for nom in noms:
        per_plec = [estadistic(nom, f, None) for f in range(plecs)]
        files = per_plec + [agrega(per_plec)]
        claus = claus or list(files[0].keys())
        resultat[nom] = np.array([[fila[k] for k in claus] for fila in files])
    return claus, resultat


def executa_bootstrap(noms, plecs, estadistic, es_positiu, repliques, llavor, cada=0, avis=None):
    """Rèpliques del bootstrap: {nom: matriu (rèpliques, plecs i agregat, claus)} i les claus."""
    rng = np.random.default_rng(llavor)
    claus, resultat = None, {}
    for b in range(repliques):
        comptes = comptes_clusters(rng, es_positiu)
        for nom in noms:
            per_plec = [estadistic(nom, f, comptes) for f in range(plecs)]
            files = per_plec + [agrega(per_plec)]
            claus = claus or list(files[0].keys())
            if nom not in resultat:
                resultat[nom] = np.empty((repliques, plecs + 1, len(claus)))
            resultat[nom][b] = np.array([[fila[k] for k in claus] for fila in files])
        if cada and avis and (b + 1) % cada == 0:
            avis(f"Bootstrap: {b + 1} de {repliques} rèpliques")
    return claus, resultat


def interval(extraccions: np.ndarray, nivell: float = 0.95) -> np.ndarray:
    """Interval percentil: matriu (2, ...) amb el límit inferior i el superior."""
    a = (1.0 - nivell) / 2.0 * 100.0
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", RuntimeWarning
        )  # claus sense valors (precisió sense alertes)
        return np.nanpercentile(extraccions, [a, 100.0 - a], axis=0)


def diferencia_aparellada(extraccions_a, extraccions_b, punt_a, punt_b, nivell: float = 0.95):
    """Diferència aparellada A − B: estimació, límits i fracció de rèpliques amb A > B."""
    d = extraccions_a - extraccions_b
    limits = interval(d, nivell)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fraccio = np.nanmean(np.where(np.isnan(d), np.nan, d > 0), axis=0)
    return punt_a - punt_b, limits[0], limits[1], fraccio


def soroll_llavors(punts: list[np.ndarray]):
    """Diferència màxima entre llavors del mateix model (regla placebo; Bouthillier et al., 2021).
    Retorna None si hi ha menys de dues llavors."""
    if len(punts) < 2:
        return None
    a = np.stack(punts)
    return np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
