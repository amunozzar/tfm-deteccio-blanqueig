"""Bloc 4b: microlots. Variables fora de línia i motor de servei amb la mateixa definició.

Un lot es defineix pel temps: el lot d'una transacció comença a floor(timestamp / delta) · delta,
amb delta múltiple de 60 s que divideix un dia (1, 5, 15 min i 1 h). No es defineix per un nombre
fix de files: això partiria minuts i faria arbitrari l'ordre dins del minut.

Definició (única per a l'entrenament i el servei): per a una transacció del lot que comença a B,
les variables dels grups 2 i 3 només depenen de les transaccions de lots anteriors; les del mateix
lot no es veuen entre elles. Les finestres són [B - W, B) i les recències es mesuren entre inicis
de lot. Dins d'un lot l'ordre és id_transaccio. El grup 1 és de fila i fa servir la marca de temps
de la pròpia transacció. Amb delta = 60 s (la marca de temps té resolució de minut) la definició
coincideix exactament amb la matriu del Bloc 4a.

  construeix_per_lots(taula, finestres, delta)   versió fora de línia
  MotorServei                                    estat incremental: variables(lot, B) amb l'estat
                                                 anterior i actualitza() després
  serveix(taula, finestres, delta, model)        bucle de servei: puntua cada lot amb l'estat
                                                 anterior i l'actualitza després

Aquest fitxer no llegeix mai etiquetes: l'entrada són només les columnes de matriu.COLUMNES_ENTRADA.
"""

import time
from collections import deque
from math import log10

import numpy as np
import polars as pl

from tfm_aml.variables import comportament, graf, matriu, transaccionals

DELTAS = (60, 300, 900, 3600)
DELTA_REFERENCIA = 60
NAN = float("nan")
CENTIMS_SORTIDA = (pl.col("import_pagat_usd") * 100.0).round().cast(pl.Int64)
CENTIMS_ENTRADA = (pl.col("import_rebut_usd") * 100.0).round().cast(pl.Int64)
ZEROS = (0, 0, 0.0, 0.0, 0)


def comprova_delta(delta) -> int:
    d = int(delta)
    if d != delta or d < 60 or d % 60 != 0 or 86400 % d != 0:
        raise ValueError(f"Delta no vàlid: {delta} (ha de ser múltiple de 60 s i dividir un dia).")
    return d


def inici_lot(delta) -> pl.Expr:
    return pl.col("timestamp").dt.truncate(f"{comprova_delta(delta)}s")


# Versió fora de línia


def construeix_per_lots(
    taula: pl.DataFrame, finestres, delta=DELTA_REFERENCIA, hores=graf.HORES_GRAF, tope=graf.TOPE
) -> pl.DataFrame:
    """id_transaccio i les variables (Float32), ordenat per id_transaccio, amb l'inici del lot com
    a instant dels grups 2 i 3."""
    columnes = matriu.columnes_variables(finestres, hores)
    taula = taula.select(matriu.COLUMNES_ENTRADA)
    estat = taula.with_columns(inici_lot(delta).alias("timestamp"))
    grup1 = transaccionals.transaccionals(taula)
    grup2 = comportament.comportament(estat, tuple(finestres))
    grup3 = graf.calcula_graf(estat, hores, tope)
    resultat = grup1.join(grup2, on="id_transaccio", how="inner").join(
        grup3, on="id_transaccio", how="inner"
    )
    if resultat.height != taula.height:
        raise AssertionError("El nombre de files de la matriu no coincideix amb les transaccions.")
    return resultat.select("id_transaccio", *[pl.col(c).cast(pl.Float32) for c in columnes]).sort(
        "id_transaccio"
    )


# Estat incremental


class MotorServei:
    """Estat dels grups 2 i 3. Per a cada lot: variables(lot, B) amb l'estat anterior i, després,
    actualitza()."""

    def __init__(self, finestres, delta=DELTA_REFERENCIA, hores=graf.HORES_GRAF, tope=graf.TOPE):
        self.finestres = tuple(finestres)
        self.delta = comprova_delta(delta)
        self.segons = {f: comportament.HORES_FINESTRA[f] * 3600 for f in self.finestres}
        self.columnes = matriu.columnes_variables(self.finestres, hores)
        self.n_grup1 = len(transaccionals.GRUP1)
        self.graf = graf.EstatGraf(int(hores) * 3600, tope)
        self.codis: dict = {}
        # compte: [sortides, entrades, cèntims sortints, cèntims entrants, contraparts noves]
        self.sumes: dict = {f: {} for f in self.finestres}
        # (B, compte, increments dels cinc estadístics), per expulsar de cada finestra
        self.diaris: dict = {f: deque() for f in self.finestres}
        self.darrer: dict = {}  # compte: darrer inici de lot amb activitat
        # (compte << 32) + contrapart: primer inici de lot en què interactuen
        self.primer: dict = {}
        self.darrer_lot = None
        self.pendent = None

    def codi(self, compte) -> int:
        codi = self.codis.get(compte)
        if codi is None:
            codi = self.codis[compte] = len(self.codis)
        return codi

    def expulsa(self, b: int) -> None:
        for f in self.finestres:
            limit = b - self.segons[f]
            diari, sumes = self.diaris[f], self.sumes[f]
            while diari and diari[0][0] < limit:
                e = diari.popleft()
                s = sumes[e[1]]
                s[0] -= e[2]
                s[1] -= e[3]
                s[2] -= e[4]
                s[3] -= e[5]
                s[4] -= e[6]

    def grup2(self, compte: int, b: int) -> list:
        sortida = []
        for f in self.finestres:
            s = self.sumes[f].get(compte)
            if s is None:
                sortida.extend(ZEROS)
            else:
                sortida.extend(
                    (s[0], s[1], log10(s[2] / 100.0 + 1.0), log10(s[3] / 100.0 + 1.0), s[4])
                )
        darrer = self.darrer.get(compte)
        sortida.append(log10(1.0 + (b - darrer)) if darrer is not None else NAN)
        return sortida

    def variables(self, lot: pl.DataFrame, b) -> tuple[np.ndarray, np.ndarray]:
        """(id_transaccio, matriu Float32) del lot que comença a b (segons d'època), amb l'estat
        anterior. No actualitza l'estat."""
        if self.pendent is not None:
            raise RuntimeError("Falta actualitza() del lot anterior abans de puntuar-ne un de nou.")
        b = int(b)
        if self.darrer_lot is not None and b <= self.darrer_lot:
            raise ValueError("Els lots han d'arribar en ordre temporal estricte.")
        lot = lot.sort("id_transaccio")
        n = lot.height
        if n:
            segons = lot["timestamp"].dt.epoch("s").to_numpy()
            if np.any((segons // self.delta) * self.delta != b):
                raise ValueError("Hi ha transaccions que no pertanyen al lot.")
        grup1 = (
            transaccionals.transaccionals(lot).select(transaccionals.GRUP1).to_numpy()
            if n
            else np.empty((0, self.n_grup1), np.float32)
        )
        centims = lot.select(CENTIMS_SORTIDA.alias("s"), CENTIMS_ENTRADA.alias("e"))
        sortints, entrants = centims["s"].to_list(), centims["e"].to_list()
        origens = [self.codi(x) for x in lot["compte_origen"].to_list()]
        destins = [self.codi(x) for x in lot["compte_desti"].to_list()]
        self.graf.expulsa(b)
        self.expulsa(b)
        sortida = np.empty((n, len(self.columnes)), dtype=np.float32)
        sortida[:, : self.n_grup1] = grup1
        variables_graf, variables_grup2 = self.graf.variables, self.grup2
        for q in range(n):
            a, c = origens[q], destins[q]
            sortida[q, self.n_grup1 :] = (
                variables_grup2(a, b) + variables_grup2(c, b) + list(variables_graf(b, a, c))
            )
        self.pendent = (b, n, origens, destins, sortints, entrants)
        return lot["id_transaccio"].to_numpy(), sortida

    def actualitza(self) -> None:
        """Incorpora a l'estat el lot puntuat per l'últim variables()."""
        if self.pendent is None:
            raise RuntimeError("actualitza() sense cap variables() previ.")
        b, n, origens, destins, sortints, entrants = self.pendent
        primer, darrer, sumes, diaris = self.primer, self.darrer, self.sumes, self.diaris
        for q in range(n):
            a, c = origens[q], destins[q]
            clau = (a << 32) + c
            inici = primer.get(clau)
            if inici is None:
                primer[clau] = inici = b
            nova_origen = 1 if inici == b else 0
            clau = (c << 32) + a
            inici = primer.get(clau)
            if inici is None:
                primer[clau] = inici = b
            nova_desti = 1 if inici == b else 0
            sortida = (b, a, 1, 0, sortints[q], 0, nova_origen)
            entrada = (b, c, 0, 1, 0, entrants[q], nova_desti)
            for f in self.finestres:
                sumes_f, diari = sumes[f], diaris[f]
                for e in (sortida, entrada):
                    s = sumes_f.get(e[1])
                    if s is None:
                        s = sumes_f[e[1]] = [0, 0, 0, 0, 0]
                    s[0] += e[2]
                    s[1] += e[3]
                    s[2] += e[4]
                    s[3] += e[5]
                    s[4] += e[6]
                    diari.append(e)
            darrer[a] = b
            darrer[c] = b
            self.graf.insereix(b, a, c)
        self.darrer_lot = b
        self.pendent = None


# Bucle de servei


def lots(taula: pl.DataFrame, delta):
    """(inici del lot en segons, lot) en ordre temporal; dins del lot, per id_transaccio."""
    if taula.height == 0:
        return
    dades = taula.with_columns(inici_lot(delta).alias("inici_lot")).sort(
        ["inici_lot", "id_transaccio"]
    )
    inicis = dades["inici_lot"].dt.epoch("s").to_numpy()
    talls = np.flatnonzero(np.diff(inicis)) + 1
    primeres, finals = np.r_[0, talls], np.r_[talls, len(inicis)]
    for i, j in zip(primeres.tolist(), finals.tolist(), strict=True):
        yield int(inicis[i]), dades.slice(i, j - i).drop("inici_lot")


def serveix(
    taula: pl.DataFrame,
    finestres,
    delta=DELTA_REFERENCIA,
    model=None,
    hores=graf.HORES_GRAF,
    tope=graf.TOPE,
) -> dict:
    """Bucle de servei: cada lot es puntua amb l'estat anterior i l'estat s'actualitza després.

    Retorna id_transaccio, X (Float32), puntuacions (None sense model), temps per lot (s), mides
    dels lots i noms de columna."""
    from tfm_aml.avaluacio.ablacio import puntua

    motor = MotorServei(finestres, delta, hores, tope)
    ids, matrius, puntuacions, temps, mides = [], [], [], [], []
    for b, lot in lots(taula.select(matriu.COLUMNES_ENTRADA), delta):
        inici = time.perf_counter()
        identificadors, x = motor.variables(lot, b)
        s = None if model is None else puntua(model, x)
        motor.actualitza()
        temps.append(time.perf_counter() - inici)
        mides.append(len(identificadors))
        ids.append(identificadors)
        matrius.append(x)
        if s is not None:
            puntuacions.append(s)
    n_columnes = len(motor.columnes)
    return {
        "id_transaccio": np.concatenate(ids) if ids else np.empty(0, np.uint32),
        "X": np.concatenate(matrius) if matrius else np.empty((0, n_columnes), np.float32),
        "puntuacions": (
            (np.concatenate(puntuacions) if puntuacions else np.empty(0, np.float32))
            if model is not None
            else None
        ),
        "temps": np.asarray(temps),
        "mides": np.asarray(mides),
        "columnes": motor.columnes,
    }
