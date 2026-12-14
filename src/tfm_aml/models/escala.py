"""Bloc 5b: E2, E3 i E4 (XGBoost ajustat amb Optuna per plec) als tres plecs del protocol v1.

  bloc5 escala --model e2                 un estudi d'Optuna per plec (llavor 0)
  bloc5 escala --model e2 --llavors 5     les llavors 1 a 4 reutilitzen els hiperparàmetres de la 0
  bloc5 escala --model e4 --tast --proves 3 --plecs F3    tast de durada (no compta com a resultat)

Les sortides tenen el format del Bloc 3c, de manera que «bloc3 informe-protocol» les llegeix com a
models nous. L'historial de proves de cada estudi es desa a reports/escala/protocol-v1/<model>.
El model només veu les etiquetes d'entrenament i de validació: la prova només es puntua, i els
llindars es calculen amb la validació i es desen abans de mirar cap etiqueta de prova.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.context import construeix_context
from tfm_aml.avaluacio.execucio import carpetes, info_buida
from tfm_aml.avaluacio.metriques import ALERTES_REFERENCIA
from tfm_aml.avaluacio.plecs import fes_plecs
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL, protocol_congelat
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.energia import mesura_emissions
from tfm_aml.models import gbdt
from tfm_aml.models.linies_base import carrega_columnes, comprova_alineacio, desa_plec
from tfm_aml.registre import assegura_registrada

registre = missatges.obte(__name__)

RUTA_PROVES = RUTA_INFORMES / "escala"
ETIQUETA_TAST = "tast"


def assegura_especificacio(decisio: str, signatura: str) -> None:
    """La signatura de l'especificació ha de ser a l'entrada del registre."""
    entrada = assegura_registrada(decisio)
    if signatura not in json.dumps(entrada, ensure_ascii=False):
        raise SystemExit(
            f"L'especificació del codi (signatura {signatura[:12]}) no és la registrada a "
            f"{decisio}: "
            "ha canviat després del registre i cal una entrada nova."
        )


def desa_proves(files, model: str, plec: str, etiqueta: str = ETIQUETA) -> Path:
    ruta = RUTA_PROVES / etiqueta / model / f"{plec}_proves.csv"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(files).write_csv(ruta)
    return ruta


def parametres_llavor0(carpeta: Path, plec: str) -> dict:
    fitxer = carpeta / f"{plec}_s0.json"
    if not fitxer.exists():
        raise SystemExit(
            f"Falta {fitxer.name}: les llavors addicionals reutilitzen els hiperparàmetres de la "
            "llavor 0. Executa primer el model amb la llavor 0."
        )
    return json.loads(fitxer.read_text(encoding="utf-8"))["parametres"]


def executa_plec(
    model: str,
    plec,
    llavor: int,
    x,
    ctx,
    tram,
    dispositiu: str,
    proves: int,
    variant: Optional[dict] = None,
    tast: bool = False,
):
    """Un plec i una llavor. variant: None (escala principal, D11) o la descripció d'una variant
    (D12 a D14, vegeu variants.descripcio): amb mode «ajust», la llavor 0 fa un estudi nou i les
    altres reutilitzen els seus hiperparàmetres; amb mode «reajust», cap llavor no fa cap estudi i
    els hiperparàmetres surten de carpeta_parametres."""
    variant = variant or {}
    x_e, y_e = x[plec.entrenament], ctx.y[plec.entrenament]
    x_v, y_v = x[plec.validacio], ctx.y[plec.validacio]
    mode = variant.get("mode", "ajust")
    ajust = mode == "ajust" and llavor == 0
    caixa: dict = {}
    with mesura_emissions("protocol", caixa):
        if ajust:
            r = gbdt.ajusta(
                x_e,
                y_e,
                x_v,
                y_v,
                proves=proves,
                llavor=0,
                dispositiu=dispositiu,
                avis=registre.info,
                espai=variant.get("espai"),
                rondes_parada=variant.get("rondes_parada"),
                scale_pos_weight=variant.get("scale_pos_weight"),
            )
        else:
            carpeta = variant.get("carpeta_parametres") or carpetes(model)[0]
            r = gbdt.reajusta(
                x_e,
                y_e,
                x_v,
                y_v,
                parametres_llavor0(carpeta, plec.nom),
                llavor,
                dispositiu=dispositiu,
                rondes_parada=variant.get("rondes_parada"),
                scale_pos_weight=variant.get("scale_pos_weight"),
            )
    del x_e, x_v
    inici = time.perf_counter()
    s_prova = gbdt.puntua(r["model"], x[plec.prova], r["arbres"])
    segons_puntuacio = time.perf_counter() - inici
    s_tram = gbdt.puntua(r["model"], x[tram], r["arbres"]) if tram is not None else None
    info = info_buida()
    info.update(
        segons_entrenament=r["segons"],
        segons_puntuacio=segons_puntuacio,
        bytes_model=len(r["dades"]),
        kg_co2=caixa["kg_co2"],
        n_arbres=r["arbres"],
        dispositiu=dispositiu,
        parametres=r["parametres"],
        ap_validacio=r["ap_validacio"],
        segons_millor=r["segons_millor"],
        proves=r["proves"],
        podades=r["podades"],
        millor_prova=r["millor_prova"],
        ap_partida=r["ap_partida"],
        signatura_d11=gbdt.signatura(),
        n_variables=int(x.shape[1]),
    )
    if variant.get("decisio"):
        info["variant"] = variant["nom"]
        info[f"signatura_{variant['decisio'].lower()}"] = variant["signatura"]
        if variant.get("rondes_parada") is not None:
            info["rondes_parada"] = variant["rondes_parada"]
        if variant.get("scale_pos_weight") is not None:
            info["scale_pos_weight"] = variant["scale_pos_weight"]
    if tast:
        return None, info, r
    llindars = desa_plec(model, plec, r["s_validacio"], s_prova, s_tram, info, ctx, llavor)
    if ajust:
        desa_proves(r["files_proves"], model, plec.nom)
    return llindars, info, r


def carrega_matriu(noms, ctx) -> np.ndarray:
    taula = carrega_columnes(noms)
    comprova_alineacio(ctx.hores, taula, ctx.inici)
    x = np.ascontiguousarray(taula.select(noms).to_numpy().astype(np.float32))
    del taula
    gc.collect()
    return x


def executa_model(
    model: str,
    noms,
    llavors: int,
    dispositiu: str,
    forca: bool,
    proves: int,
    plecs_demanats=None,
    variant: Optional[dict] = None,
    tast: bool = False,
) -> None:
    protocol = protocol_congelat()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol)
    noms_plecs = [p.nom for p in plecs]
    demanats = set(plecs_demanats or noms_plecs)
    if demanats - set(noms_plecs):
        raise SystemExit(f"Plecs desconeguts: {sorted(demanats - set(noms_plecs))}")
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    x = carrega_matriu(noms, ctx)
    informes = RUTA_INFORMES_PROTOCOL / ETIQUETA / model
    registre.info(
        f"Model {model}, protocol {ETIQUETA if not tast else ETIQUETA_TAST}, plecs "
        f"{sorted(demanats)}, {len(noms)} variables, {proves} proves, {llavors} llavors, "
        f"{dispositiu}, capacitat {ALERTES_REFERENCIA:.0f} alertes al dia"
    )
    for llavor in range(llavors):
        for plec in plecs:
            if plec.nom not in demanats:
                continue
            if not tast and (informes / f"{plec.nom}_s{llavor}.json").exists() and not forca:
                registre.info(f"{plec.nom} llavor {llavor}: ja calculat")
                continue
            registre.info(
                f"{plec.nom} llavor {llavor}: entrenament {len(plec.entrenament)} files, validació "
                f"{len(plec.validacio)}"
            )
            ultim = plec is plecs[-1]
            llindars, info, _ = executa_plec(
                model,
                plec,
                llavor,
                x,
                ctx,
                tram if ultim else None,
                dispositiu,
                proves,
                variant,
                tast,
            )
            extra = ""
            if info["proves"] > 0:
                extra = (
                    f" (partida {info['ap_partida']:.4f}), {info['proves']} proves "
                    f"({info['podades']} podades), millor la {info['millor_prova']}"
                )
            llindar = "" if llindars is None else f"; llindar de 240 al dia {llindars['k240']:.5f}"
            registre.info(
                f"{plec.nom} llavor {llavor}: {info['n_arbres']} arbres, AP de validació "
                f"{info['ap_validacio']:.4f}{extra}, {info['segons_entrenament']:.0f} s{llindar}"
            )
            gc.collect()


def escala(arguments: list[str]) -> int:
    """Tasca «bloc5 escala»."""
    lector = argparse.ArgumentParser(prog="bloc5 escala")
    lector.add_argument("--model", choices=gbdt.MODELS, required=True)
    lector.add_argument("--llavors", type=int, default=1)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    lector.add_argument("--tast", action="store_true", help="prova de durada; no desa res")
    lector.add_argument("--proves", type=int, default=None, help="només amb --tast")
    lector.add_argument("--plecs", nargs="+", default=None, help="només amb --tast")
    opcions = lector.parse_args(arguments)
    if opcions.llavors < 1:
        raise SystemExit("--llavors ha de ser com a mínim 1.")
    if not opcions.tast and (opcions.proves is not None or opcions.plecs):
        raise SystemExit("--proves i --plecs només es poden fer servir amb --tast.")
    assegura_especificacio(gbdt.DECISIO, gbdt.signatura())
    proves = int(gbdt.ESPECIFICACIO["proves"] if opcions.proves is None else opcions.proves)
    inici = time.perf_counter()
    executa_model(
        opcions.model,
        gbdt.columnes(opcions.model),
        opcions.llavors,
        opcions.dispositiu,
        opcions.forca,
        proves,
        opcions.plecs,
        tast=opcions.tast,
    )
    registre.info(f"Temps total: {time.perf_counter() - inici:.0f} s")
    return 0


def variant(arguments: list[str]) -> int:
    """Tasca «bloc5 variant»: una variant de D12, D13 o D14 (cinc llavors per defecte)."""
    from tfm_aml.models import variants

    lector = argparse.ArgumentParser(prog="bloc5 variant")
    lector.add_argument("--model", choices=["e3", "e4"], required=True)  # s4 a s6: només e4
    lector.add_argument("--variant", choices=list(variants.VARIANTS), required=True)
    lector.add_argument("--llavors", type=int, default=5)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    nom = variants.nom_model(opcions.model, opcions.variant)
    descripcio = variants.descripcio(opcions.model, opcions.variant)
    assegura_especificacio(gbdt.DECISIO, gbdt.signatura())
    assegura_especificacio(descripcio["decisio"], descripcio["signatura"])
    inici = time.perf_counter()
    executa_model(
        nom,
        variants.columnes(opcions.model, opcions.variant),
        opcions.llavors,
        opcions.dispositiu,
        opcions.forca,
        int(gbdt.ESPECIFICACIO["proves"]),
        variant=descripcio,
    )
    registre.info(f"Temps total: {time.perf_counter() - inici:.0f} s")
    return 0
