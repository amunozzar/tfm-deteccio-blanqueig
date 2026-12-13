"""Particions temporals.

De moment només conté els talls cronològics 60/20/20, que el Bloc 1 necessita per estimar els
tipus de canvi només amb l'entrenament. El Bloc 3 hi afegirà els plecs del protocol.
"""

from datetime import datetime

import polars as pl

FRACCIO_ENTRENAMENT = 0.6
FRACCIO_VALIDACIO = 0.2
FORMAT_TALL = "%Y-%m-%d %H:%M"


def talls_cronologics(
    marques: pl.Series,
    fraccio_entrenament: float = FRACCIO_ENTRENAMENT,
    fraccio_validacio: float = FRACCIO_VALIDACIO,
) -> tuple[datetime, datetime]:
    """Talls de la partició cronològica definits sobre les marques de temps.

    El tall és la marca de temps de la posició int(fracció · n) de les marques ordenades. Com
    que la partició es fa amb «marca < tall», les transaccions d'un mateix minut sempre queden
    a la mateixa partició.

    Arguments:
        marques: Marques de temps de totes les transaccions.
        fraccio_entrenament: Fracció aproximada de files per a l'entrenament.
        fraccio_validacio: Fracció aproximada de files per a la validació.

    Retorna:
        El final de l'entrenament i el final de la validació.
    """
    ordenades = marques.sort()
    n = len(ordenades)
    final_entrenament = ordenades[int(fraccio_entrenament * n)]
    final_validacio = ordenades[int((fraccio_entrenament + fraccio_validacio) * n)]
    return final_entrenament, final_validacio


def afegeix_particio(
    transaccions: pl.DataFrame, final_entrenament: datetime, final_validacio: datetime
) -> pl.DataFrame:
    """Afegeix la columna «particio» (entrenament, validacio o prova) segons els talls."""
    return transaccions.with_columns(
        pl.when(pl.col("timestamp") < final_entrenament)
        .then(pl.lit("entrenament"))
        .when(pl.col("timestamp") < final_validacio)
        .then(pl.lit("validacio"))
        .otherwise(pl.lit("prova"))
        .alias("particio")
    )
