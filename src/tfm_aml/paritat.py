"""Comparacions de paritat amb el projecte antic (regla R1 de l'entrada D0).

Els valors enters, booleans, de text i de data han de ser idèntics. Els reals poden diferir com
a màxim en TOLERANCIA vegades el màxim entre 1 i el valor absolut antic.
"""

from typing import Any, Optional

import polars as pl

TOLERANCIA = 1e-9

Resultat = tuple[bool, str]


def diferencia_relativa(nova: pl.Series, antiga: pl.Series) -> float:
    """Diferència relativa màxima entre dues columnes reals (0 si són idèntiques)."""
    escala = antiga.abs().clip(lower_bound=1.0)
    diferencies = ((nova - antiga).abs() / escala).fill_nan(0.0)
    maxim = diferencies.max()
    return 0.0 if maxim is None else float(maxim)


def compara_columna(nova: pl.Series, antiga: pl.Series, tolerancia: float) -> Optional[str]:
    """Retorna una descripció de la diferència, o None si les columnes coincideixen."""
    if nova.dtype != antiga.dtype:
        return f"tipus diferent ({nova.dtype} i {antiga.dtype})"
    if not nova.is_null().equals(antiga.is_null()):
        return "els valors nuls no coincideixen"
    if nova.dtype.is_float():
        maxim = diferencia_relativa(nova, antiga)
        return None if maxim <= tolerancia else f"diferència relativa màxima {maxim:.3e}"
    iguals = nova.eq_missing(antiga).all()
    return None if iguals else f"{int((~nova.eq_missing(antiga)).sum())} valors diferents"


def compara_taules(
    nova: pl.DataFrame,
    antiga: pl.DataFrame,
    correspondencia: dict[str, str],
    tolerancia: float = TOLERANCIA,
) -> Resultat:
    """Compara dues taules fila a fila després de reanomenar les columnes antigues.

    Arguments:
        nova: Taula del projecte nou.
        antiga: Taula del projecte antic.
        correspondencia: Nom antic de cada columna i el seu nom nou.
        tolerancia: Diferència relativa màxima admesa a les columnes reals.

    Retorna:
        Si les taules coincideixen i una descripció breu.
    """
    antiga = antiga.rename(
        {vell: nou for vell, nou in correspondencia.items() if vell in antiga.columns}
    )
    falten = sorted(set(antiga.columns) - set(nova.columns))
    sobren = sorted(set(nova.columns) - set(antiga.columns))
    if falten or sobren:
        return False, f"columnes que falten: {falten}; columnes que sobren: {sobren}"
    if nova.height != antiga.height:
        return False, f"{nova.height} files i l'antiga en té {antiga.height}"
    errors = []
    for columna in antiga.columns:
        problema = compara_columna(nova[columna], antiga[columna], tolerancia)
        if problema:
            errors.append(f"{columna}: {problema}")
    if errors:
        return False, "; ".join(errors)
    return True, f"{nova.height} files i {nova.width} columnes coincideixen"


def renombra_claus(valor: Any, correspondencia: dict[str, str]) -> Any:
    """Aplica la correspondència de noms a les claus d'un diccionari, també a les niades."""
    if isinstance(valor, dict):
        return {
            correspondencia.get(clau, clau): renombra_claus(v, correspondencia)
            for clau, v in valor.items()
        }
    return valor


def diferencies_valors(nou: Any, antic: Any, cami: str, tolerancia: float) -> list[str]:
    """Llista de diferències entre dos valors (diccionaris, llistes, reals o altres)."""
    if isinstance(nou, dict) and isinstance(antic, dict):
        if set(nou) != set(antic):
            return [f"{cami or 'arrel'}: claus diferents ({sorted(set(nou) ^ set(antic))})"]
        return [
            d
            for clau in nou
            for d in diferencies_valors(nou[clau], antic[clau], f"{cami}/{clau}", tolerancia)
        ]
    if isinstance(nou, float) or isinstance(antic, float):
        escala = max(1.0, abs(float(antic)))
        iguals = abs(float(nou) - float(antic)) / escala <= tolerancia
        return [] if iguals else [f"{cami}: {nou} i {antic}"]
    return [] if nou == antic else [f"{cami}: {nou} i {antic}"]


def compara_diccionaris(
    nou: dict[str, Any],
    antic: dict[str, Any],
    correspondencia: dict[str, str],
    tolerancia: float = TOLERANCIA,
) -> Resultat:
    """Compara dos diccionaris (per exemple, dos informes JSON) amb noms de claus nous."""
    diferencies = diferencies_valors(nou, renombra_claus(antic, correspondencia), "", tolerancia)
    if diferencies:
        return False, "; ".join(diferencies[:5])
    return True, f"{len(nou)} camps coincideixen"
