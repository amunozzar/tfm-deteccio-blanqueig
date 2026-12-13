"""Bloc 3a: esquemes de partició de l'experiment d'ablació.

Tots els esquemes fan servir la mateixa prova (el nucli de la partició de prova cronològica) i
només canvien com es reparteixen entre l'entrenament i la validació les files anteriors al final
de la validació, sempre sense les hores d'arrencada:

- S1: tall cronològic (la partició del protocol).
- S1p: S1 sense els intents que continuen després del tall de cada partició (purga).
- S1sub: control de S1p; treu a l'atzar tants positius amb intent com en treu S1p, però no per
  intents sencers, per separar «quants» positius es perden de «quins» es perden.
- S2: repartiment aleatori estratificat per classe.
- S3: repartiment aleatori per blocs de temps (6 hores per defecte).
- S4: repartiment aleatori per intents (totes les files d'un intent van al mateix costat).

Els generadors aleatoris i l'ordre de les crides són els del projecte antic, perquè les
particions han de coincidir exactament (regla R1 de D0).
"""

import numpy as np

from tfm_aml.avaluacio.context import Context

ESQUEMES = ["S1", "S1p", "S2", "S3", "S4", "S1sub"]


def generador(esquema: str, llavor: int) -> np.random.Generator:
    return np.random.default_rng([llavor, ESQUEMES.index(esquema)])


def cronologica(ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.flatnonzero(ctx.univers & ctx.es_entrenament),
        np.flatnonzero(ctx.univers & ctx.es_validacio),
    )


def purgada(ctx: Context) -> tuple[np.ndarray, np.ndarray]:
    """S1 sense les files dels intents que acaben després del tall de la seva partició."""
    with np.errstate(invalid="ignore"):
        conserva_entrenament = ~(
            ctx.amb_intent & (ctx.darrera_hora_intent >= ctx.hora_final_entrenament)
        )
        conserva_validacio = ~(
            ctx.amb_intent & (ctx.darrera_hora_intent >= ctx.hora_final_validacio)
        )
    return (
        np.flatnonzero(ctx.univers & ctx.es_entrenament & conserva_entrenament),
        np.flatnonzero(ctx.univers & ctx.es_validacio & conserva_validacio),
    )


def subcontrol(ctx: Context, llavor: int) -> tuple[np.ndarray, np.ndarray]:
    """S1sub: la validació de S1 i tants positius amb intent com S1p, eliminats a l'atzar."""
    entrenament, validacio = cronologica(ctx)
    entrenament_purgat, _ = purgada(ctx)
    amb_intent = (ctx.y[entrenament] == 1) & ctx.amb_intent[entrenament]
    amb_intent_purgat = (ctx.y[entrenament_purgat] == 1) & ctx.amb_intent[entrenament_purgat]
    a_treure = int(amb_intent.sum() - amb_intent_purgat.sum())
    candidats = entrenament[amb_intent]
    treure = generador("S1sub", llavor).choice(candidats, a_treure, replace=False)
    return np.setdiff1d(entrenament, treure), validacio


def aleatoria(ctx: Context, conjunt: np.ndarray, rng, fraccio: float) -> np.ndarray:
    """S2: True per a les files d'entrenament, triades a l'atzar dins de cada classe."""
    entrenament = np.zeros(len(conjunt), dtype=bool)
    for classe in (0, 1):
        posicions = np.flatnonzero(ctx.y[conjunt] == classe)
        permutacio = rng.permutation(len(posicions))
        entrenament[posicions[permutacio[: int(round(fraccio * len(posicions)))]]] = True
    return entrenament


def per_blocs(
    ctx: Context, conjunt: np.ndarray, rng, fraccio: float, hores_bloc: float
) -> np.ndarray:
    """S3: blocs de temps sencers a l'atzar fins a cobrir la fracció d'entrenament."""
    blocs = np.floor(ctx.hores[conjunt] / hores_bloc).astype(np.int64)
    unics, invers = np.unique(blocs, return_inverse=True)
    invers = invers.reshape(-1)
    mides = np.bincount(invers)
    ordre = rng.permutation(len(unics))
    k = int(np.searchsorted(np.cumsum(mides[ordre]), fraccio * len(conjunt))) + 1
    bloc_entrenament = np.zeros(len(unics), dtype=bool)
    bloc_entrenament[ordre[:k]] = True
    return bloc_entrenament[invers]


def per_intents(ctx: Context, conjunt: np.ndarray, rng, fraccio: float) -> np.ndarray:
    """S4: un sol nombre aleatori per intent, de manera que tot l'intent va al mateix costat."""
    intents = ctx.intent[conjunt]
    u = rng.random(len(conjunt))
    amb = intents >= 0
    unics = np.unique(intents[amb])
    u[amb] = rng.random(len(unics))[np.searchsorted(unics, intents[amb])]
    return u < fraccio


def particio_esquema(
    esquema: str, llavor: int, ctx: Context, fraccio: float, hores_bloc: float = 6.0
) -> tuple[np.ndarray, np.ndarray]:
    """Índexs d'entrenament i de validació de l'esquema i la llavor donats."""
    if esquema == "S1":
        return cronologica(ctx)
    if esquema == "S1p":
        return purgada(ctx)
    if esquema == "S1sub":
        return subcontrol(ctx, llavor)
    conjunt = np.flatnonzero(ctx.univers & (ctx.hores < ctx.hora_final_validacio))
    rng = generador(esquema, llavor)
    if esquema == "S2":
        entrenament = aleatoria(ctx, conjunt, rng, fraccio)
    elif esquema == "S3":
        entrenament = per_blocs(ctx, conjunt, rng, fraccio, hores_bloc)
    elif esquema == "S4":
        entrenament = per_intents(ctx, conjunt, rng, fraccio)
    else:
        raise ValueError(f"Esquema desconegut: {esquema}")
    return conjunt[entrenament], conjunt[~entrenament]
