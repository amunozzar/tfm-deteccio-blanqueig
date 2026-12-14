"""Bloc 4a: grup 3, estructura local del graf de comptes amb un estat incremental.

Definició única per a l'entrenament i el servei (el motor de microlots del Bloc 4b fa servir la
mateixa classe). Per a una transacció de l'instant t amb origen a i destí b, l'estat només conté
les transaccions amb marca de temps estrictament anterior a t: les del mateix minut s'insereixen
després de calcular les variables de tot el minut.

Variables (els temps, en segons):
  Historial de la parella, sense finestra (tota la història observada):
    g3_parella_n             transaccions anteriors de a cap a b
    g3_parella_recencia      log10(1 + segons des de l'última de a cap a b); NaN si no n'hi ha
    g3_inversa_n             transaccions anteriors de b cap a a (reciprocitat)
    g3_inversa_recencia      log10(1 + segons des de l'última de b cap a a); NaN si no n'hi ha
  Estructura local a la finestra [t - W, t), amb W = 24 h (D8):
    g3_cicles2_W             transaccions de b cap a a (cicle de longitud 2 que tanca aquesta)
    g3_cicles3_W             comptes c, diferents de a i de b, amb b → c (t1) i c → a (t2), t1 < t2
    g3_abanic_sortida2_W     comptes y a dos salts de a: a → x (t1), x → y (t2), t1 < t2, y ≠ a
    g3_abanic_entrada2_W     comptes y a dos salts cap a b: y → x (t1), x → b (t2), t1 < t2, y ≠ b

Els autobucles no formen part del graf de la finestra (sí que compten a l'historial de la
parella). Cada llista que es recorre es limita a les seves darreres «tope» arestes de la finestra,
per ordre (temps, id_transaccio): el cost per transacció queda acotat i el càlcul per lots i el de
flux coincideixen exactament. L'aresta c → a que tanca un cicle de 3 es consulta a l'historial de
la parella: si és posterior a t1, cau sempre dins de la finestra. No hi ha cap mètrica global del
graf.
"""

import math
import warnings
from collections import deque

import numpy as np
import polars as pl

COLUMNES_ENTRADA = ["id_transaccio", "timestamp", "compte_origen", "compte_desti"]
DECISIO = "D8"
HORES_GRAF = 24
TOPE = 50
HISTORIAL = ("parella_n", "parella_recencia", "inversa_n", "inversa_recencia")
FINESTRA = ("cicles2", "cicles3", "abanic_sortida2", "abanic_entrada2")
NAN = float("nan")
ETIQUETES = {
    "parella_n": "Transaccions anteriors de la parella",
    "parella_recencia": "Temps des de l'última de la parella (log10 s)",
    "inversa_n": "Transaccions anteriors de la parella inversa",
    "inversa_recencia": "Temps des de l'última de la parella inversa (log10 s)",
    "cicles2": "Cicles de longitud 2",
    "cicles3": "Cicles de longitud 3",
    "abanic_sortida2": "Abanic de sortida a dos salts",
    "abanic_entrada2": "Abanic d'entrada a dos salts",
}


def etiqueta_finestra(hores) -> str:
    return f"{int(hores)}h"


def noms_variables(hores=HORES_GRAF) -> list[str]:
    return [f"g3_{n}" for n in HISTORIAL] + [f"g3_{n}_{etiqueta_finestra(hores)}" for n in FINESTRA]


class EstatGraf:
    """Estat incremental del graf. Els comptes són enters no negatius (menors que 2**31) i el
    temps, segons enters. Per a cada minut t: expulsa(t); variables(t, a, b) per a cada transacció
    del minut; insereix(t, a, b) per a cada transacció del minut, en ordre d'id_transaccio."""

    def __init__(self, segons_finestra: int = HORES_GRAF * 3600, tope: int = TOPE):
        self.finestra = int(segons_finestra)
        self.tope = int(tope)
        self.n_parella: dict[int, int] = {}  # (a << 32) + b: nombre de transaccions de a cap a b
        self.darrera_parella: dict[int, int] = {}  # (a << 32) + b: instant de l'última
        self.sortides: dict[int, list] = {}  # a: llista de (t, destí) dins de la finestra
        self.entrades: dict[int, list] = {}  # b: llista de (t, origen) dins de la finestra
        self.diari: deque = deque()  # (t, origen, destí) en ordre d'inserció, per expulsar

    def expulsa(self, t: int) -> None:
        limit = t - self.finestra
        diari = self.diari
        while diari and diari[0][0] < limit:
            _, a, b = diari.popleft()
            llista = self.sortides[a]
            llista.pop(0)
            if not llista:
                del self.sortides[a]
            llista = self.entrades[b]
            llista.pop(0)
            if not llista:
                del self.entrades[b]

    def insereix(self, t: int, a: int, b: int) -> None:
        clau = (a << 32) + b
        self.n_parella[clau] = self.n_parella.get(clau, 0) + 1
        self.darrera_parella[clau] = t
        if a != b:
            self.sortides.setdefault(a, []).append((t, b))
            self.entrades.setdefault(b, []).append((t, a))
            self.diari.append((t, a, b))

    def variables(self, t: int, a: int, b: int) -> tuple:
        n_parella, darrera = self.n_parella, self.darrera_parella
        directa, inversa = (a << 32) + b, (b << 32) + a
        ultima_directa, ultima_inversa = darrera.get(directa), darrera.get(inversa)
        recencia_directa = (
            math.log10(1.0 + (t - ultima_directa)) if ultima_directa is not None else NAN
        )
        recencia_inversa = (
            math.log10(1.0 + (t - ultima_inversa)) if ultima_inversa is not None else NAN
        )
        tope = self.tope
        cicles2 = 0
        tancats = set()
        sortides_b = self.sortides.get(b)
        if sortides_b:
            for i, (t1, c) in enumerate(reversed(sortides_b)):
                if i >= tope:
                    break
                if c == a:
                    cicles2 += 1
                else:
                    tancament = darrera.get((c << 32) + a)
                    if tancament is not None and tancament > t1:
                        tancats.add(c)
        abanic_sortida = set()
        sortides_a = self.sortides.get(a)
        if sortides_a:
            totes = self.sortides
            for i, (t1, x) in enumerate(reversed(sortides_a)):
                if i >= tope:
                    break
                sortides_x = totes.get(x)
                if sortides_x:
                    for j, (t2, y) in enumerate(reversed(sortides_x)):
                        if j >= tope or t2 <= t1:
                            break
                        if y != a:
                            abanic_sortida.add(y)
        abanic_entrada = set()
        entrades_b = self.entrades.get(b)
        if entrades_b:
            totes = self.entrades
            for i, (t2, x) in enumerate(reversed(entrades_b)):
                if i >= tope:
                    break
                entrades_x = totes.get(x)
                if entrades_x:
                    for j, (t1, y) in enumerate(reversed(entrades_x)):
                        if j >= tope:
                            break
                        if t1 < t2 and y != b:
                            abanic_entrada.add(y)
        return (
            n_parella.get(directa, 0),
            recencia_directa,
            n_parella.get(inversa, 0),
            recencia_inversa,
            cicles2,
            len(tancats),
            len(abanic_sortida),
            len(abanic_entrada),
        )


def calcula_graf(taula: pl.DataFrame, hores=HORES_GRAF, tope=TOPE) -> pl.DataFrame:
    """id_transaccio i les vuit variables del grup 3 (Float32), ordenat per id_transaccio."""
    dades = taula.select(COLUMNES_ENTRADA).sort(["timestamp", "id_transaccio"])
    n = dades.height
    noms = noms_variables(hores)
    if n == 0:
        return pl.DataFrame(
            {
                "id_transaccio": pl.Series([], dtype=dades.schema["id_transaccio"]),
                **{c: pl.Series([], dtype=pl.Float32) for c in noms},
            }
        )
    comptes = pl.concat([dades["compte_origen"], dades["compte_desti"]]).unique()
    index = pl.DataFrame({"compte": comptes, "codi": np.arange(comptes.len(), dtype=np.int64)})

    def codis(columna: str) -> np.ndarray:
        return (
            dades.select(pl.col(columna).alias("compte"))
            .join(index, on="compte", how="left")["codi"]
            .to_numpy()
        )

    origens, destins = codis("compte_origen"), codis("compte_desti")
    segons = dades["timestamp"].dt.epoch("s").to_numpy()
    talls = np.flatnonzero(np.diff(segons)) + 1
    inicis = np.concatenate(([0], talls)).tolist()
    finals = np.concatenate((talls, [n])).tolist()
    sortida = np.empty((n, len(noms)), dtype=np.float32)
    estat = EstatGraf(int(hores) * 3600, tope)
    for i, j in zip(inicis, finals, strict=True):
        t = int(segons[i])
        estat.expulsa(t)
        origens_minut, destins_minut = origens[i:j].tolist(), destins[i:j].tolist()
        for q in range(j - i):
            sortida[i + q] = estat.variables(t, origens_minut[q], destins_minut[q])
        for q in range(j - i):
            estat.insereix(t, origens_minut[q], destins_minut[q])
    resultat = pl.DataFrame(
        {"id_transaccio": dades["id_transaccio"], **{c: sortida[:, q] for q, c in enumerate(noms)}}
    )
    return resultat.sort("id_transaccio")


def historial_parella_vectoritzat(taula: pl.DataFrame) -> pl.DataFrame:
    """Les quatre variables de l'historial de la parella amb polars, sense EstatGraf.

    Serveix de comprovació independent de la implementació incremental.
    """
    dades = taula.select(COLUMNES_ENTRADA).sort(["timestamp", "id_transaccio"])
    per_minut = (
        dades.group_by(["compte_origen", "compte_desti", "timestamp"])
        .agg(pl.len().alias("n"))
        .sort("timestamp")
        .with_columns(
            pl.col("n").cum_sum().over(["compte_origen", "compte_desti"]).alias("acumulat"),
            pl.col("timestamp").alias("timestamp_darrera"),
        )
        .select("compte_origen", "compte_desti", "timestamp", "acumulat", "timestamp_darrera")
    )

    def consulta(esquerra: pl.DataFrame) -> pl.DataFrame:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
            unio = esquerra.join_asof(
                per_minut,
                on="timestamp",
                by=["compte_origen", "compte_desti"],
                strategy="backward",
                allow_exact_matches=False,
            )
        segons = (
            (pl.col("timestamp") - pl.col("timestamp_darrera")).dt.total_seconds().cast(pl.Float64)
        )
        return unio.select(
            "id_transaccio",
            pl.col("acumulat").fill_null(0).cast(pl.Float32).alias("n"),
            (segons + 1.0).log10().fill_null(NAN).cast(pl.Float32).alias("recencia"),
        )

    directa = consulta(dades)
    inversa = consulta(
        dades.select(
            "id_transaccio",
            "timestamp",
            pl.col("compte_desti").alias("compte_origen"),
            pl.col("compte_origen").alias("compte_desti"),
        )
    )
    unio = directa.join(inversa, on="id_transaccio", suffix="_inversa")
    return unio.select(
        "id_transaccio",
        pl.col("n").alias("g3_parella_n"),
        pl.col("recencia").alias("g3_parella_recencia"),
        pl.col("n_inversa").alias("g3_inversa_n"),
        pl.col("recencia_inversa").alias("g3_inversa_recencia"),
    ).sort("id_transaccio")
