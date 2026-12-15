"""Bloc 5a: E0 (motor de regles) i E1 (regressió logística) als tres plecs del protocol v1.

  bloc5 comprova-regles   torna a calcular els llindars de configs/regles.yaml amb l'entrenament de
                          F1 (sense etiquetes) i comprova que coincideixen amb els registrats (D10)
  bloc5 executa --model e0
  bloc5 executa --model e1

Les sortides tenen el mateix format que les del Bloc 3c (puntuacions a data/processed/protocol i
llindars i eficiència a reports/protocol), de manera que «bloc3 informe-protocol» les llegeix com
a models nous. El model només veu les etiquetes d'entrenament (E1) i de validació (E1, per triar
C); les regles de l'E0 no en veuen cap. Els llindars es calculen amb la validació i es desen abans
de mirar cap etiqueta de prova.
"""

import argparse
import gc
import json
import pickle
import time

import numpy as np
import polars as pl
import yaml

from tfm_aml import missatges
from tfm_aml.avaluacio.context import construeix_context
from tfm_aml.avaluacio.execucio import carpetes, completa_info, info_buida
from tfm_aml.avaluacio.metriques import ALERTES_REFERENCIA, ajusta_llindars
from tfm_aml.avaluacio.plecs import fes_plecs
from tfm_aml.avaluacio.protocol import ETIQUETA, protocol_congelat
from tfm_aml.configuracio import RUTA_INFORMES
from tfm_aml.energia import mesura_emissions
from tfm_aml.models import logistica, regles
from tfm_aml.registre import assegura_registrada
from tfm_aml.variables import matriu
from tfm_aml.variables.finestres import limits

registre = missatges.obte(__name__)

MODELS = ("e0", "e1")
RUTA_REGLES_INFORME = RUTA_INFORMES / "regles"


# Dades


def carrega_columnes(noms) -> pl.DataFrame:
    """id_transaccio, timestamp i les columnes demanades, ordenat per id_transaccio. Les columnes
    de la matriu del Bloc 4a tenen prioritat sobre les de la taula de transaccions. No es carrega
    cap etiqueta."""
    from tfm_aml.eda.comu import carrega_taula

    noms = [n for n in dict.fromkeys(noms) if n not in ("id_transaccio", "timestamp")]
    de_la_matriu = set(pl.scan_parquet(matriu.RUTA_MATRIU).collect_schema().names())
    g = [n for n in noms if n.startswith(("gfp_", "gfpi_", "gfpa_"))]
    m = [n for n in noms if n in de_la_matriu]
    t = [n for n in noms if n not in de_la_matriu and n not in g]
    prohibides = [n for n in t if n in regles.PROHIBIDES]
    if prohibides:
        raise SystemExit(f"No es poden carregar aquestes columnes: {prohibides}")
    taula = carrega_taula().select("id_transaccio", "timestamp", *t).sort("id_transaccio")
    variables = pl.read_parquet(matriu.RUTA_MATRIU, columns=["id_transaccio", *m]).sort(
        "id_transaccio"
    )
    if not taula["id_transaccio"].equals(variables["id_transaccio"]):
        raise SystemExit("La matriu de variables no té les mateixes transaccions que la taula.")
    taula = taula.hstack(variables.drop("id_transaccio"))
    if g:
        from tfm_aml.variables.gfp import RUTA_GFP

        if not RUTA_GFP.exists():
            raise SystemExit(f"No hi ha {RUTA_GFP}: executa abans «bloc6 gfp-comprova».")
        gfp = pl.read_parquet(RUTA_GFP, columns=["id_transaccio", *g]).sort("id_transaccio")
        if not taula["id_transaccio"].cast(pl.Int64).equals(gfp["id_transaccio"].cast(pl.Int64)):
            raise SystemExit("Les variables GFP no tenen les mateixes transaccions que la taula.")
        taula = taula.hstack(gfp.drop("id_transaccio"))
    return taula.select("id_transaccio", "timestamp", *noms)


def comprova_alineacio(hores_context: np.ndarray, taula: pl.DataFrame, inici) -> None:
    hores = ((taula["timestamp"] - inici).dt.total_seconds() / 3600.0).to_numpy()
    if len(hores) != len(hores_context) or not np.allclose(hores, hores_context, atol=1e-6):
        raise SystemExit("Les files carregades no estan alineades amb les del context.")


# Regles


def text_condicio(c: dict) -> str:
    if "en" in c:
        return f"{c['columna']} en {{{', '.join(map(str, c['en']))}}}"
    q = f" (q {c['q']})" if "q" in c else ""
    return f"{c['columna']} {c['op']} {c['valor']:.6g}{q}"


def descriu(especificacio: dict) -> None:
    registre.info("Llindars (entrenament de F1, sense etiquetes):")
    for r in especificacio["regles"]:
        unio = " i " if regles.mode(r) == "totes" else " o "
        condicions = unio.join(text_condicio(c) for c in r[regles.mode(r)])
        registre.info(f"  {r['id']} {r['nom']}: {condicions}")
    s = especificacio["resum_ajust"]
    registre.info(f"Activacions a l'entrenament de F1 ({s['files']} files, {s['dies']:.2f} dies):")
    for rid, v in s["regles"].items():
        registre.info(
            f"  {rid}: {v['activacions']} files ({100 * v['fraccio']:.4f} %), "
            f"{v['per_dia']:.1f} al dia"
        )
    u = s["unio"]
    registre.info(
        f"  motor binari (alguna regla): {u['activacions']} files, {u['per_dia']:.1f} alertes al "
        f"dia (capacitat {ALERTES_REFERENCIA:.0f})"
    )


def assegura_regles_registrades(especificacio: dict) -> None:
    entrada = assegura_registrada(regles.DECISIO)
    if especificacio["signatura"] not in json.dumps(entrada, ensure_ascii=False):
        raise SystemExit(
            f"La signatura de configs/regles.yaml no és la registrada a {regles.DECISIO}: el "
            "fitxer ha canviat després del registre."
        )


def comprova_regles(arguments: list[str]) -> int:
    """Tasca «bloc5 comprova-regles»: el reajust sense etiquetes ha de donar el fitxer registrat."""
    argparse.ArgumentParser(prog="bloc5 comprova-regles").parse_args(arguments)
    especificacio = regles.carrega()
    assegura_regles_registrades(especificacio)
    lim = limits(protocol_congelat())
    taula = carrega_columnes(regles.columnes_necessaries(especificacio))
    t = taula["timestamp"]
    entrenament = taula.filter(
        (t >= lim["inici_entrenament"]) & (t < lim["final_entrenament"])
    ).drop("id_transaccio", "timestamp")
    dies = (lim["final_entrenament"] - lim["inici_entrenament"]).total_seconds() / 86400.0
    reajust = regles.ajusta(regles.sense_ajust(especificacio), entrenament, dies)
    reajust["signatura"] = regles.signatura(reajust)
    descriu(reajust)
    errors, avisos = regles.problemes_ajust(reajust)
    for a in avisos:
        registre.info(f"AVÍS: {a}")
    iguals = reajust["signatura"] == especificacio["signatura"]
    registre.info(
        "Reajust sense etiquetes: "
        + (
            f"idèntic al fitxer registrat (signatura {especificacio['signatura'][:12]})"
            if iguals
            else "DIFERENT del fitxer registrat"
        )
    )
    return 0 if iguals and not errors else 1


# Execució per plec


def informe_regles(resultats, y, noms) -> list[dict]:
    files = []
    for plec, activacions_v, activacions_p in resultats:
        for part, a, index, dies in (
            ("validacio", activacions_v, plec.validacio, plec.dies_validacio),
            ("prova", activacions_p, plec.prova, plec.dies_prova),
        ):
            for r in regles.taula_regles(a, y[index], noms, dies):
                files.append({"plec": plec.nom, "part": part, **r})
    RUTA_REGLES_INFORME.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(files).write_csv(RUTA_REGLES_INFORME / "e0_regles.csv")
    registre.info("E0 per regla a la prova (activacions al dia, precisió, recall i lift):")
    for plec, _, _ in resultats:
        registre.info(f"  {plec.nom}")
        for r in files:
            if r["plec"] == plec.nom and r["part"] == "prova":
                registre.info(
                    f"    {r['regla']}: {r['per_dia']:.1f} al dia, precisió {r['precisio']:.4f}, "
                    f"recall {r['recall']:.4f}, lift {r['lift']:.1f}"
                )
    return files


def desa_plec(model, plec, s_validacio, s_prova, s_tram, info, ctx, llavor: int = 0) -> dict:
    """Llindars només amb la validació, puntuacions en float32 i informació del plec."""
    informes, puntuacions = carpetes(model)

    def f32(a):
        return None if a is None else np.asarray(a).astype(np.float32)

    s_validacio, s_prova, s_tram = f32(s_validacio), f32(s_prova), f32(s_tram)
    llindars = ajusta_llindars(
        s_validacio.astype(np.float64), ctx.y[plec.validacio], plec.dies_validacio
    )
    info = completa_info(info, model, llavor, plec, ctx, llindars)
    vectors = {"validacio": s_validacio, "prova": s_prova}
    if s_tram is not None:
        vectors["tram"] = s_tram
    np.savez_compressed(puntuacions / f"{plec.nom}_s{llavor}.npz", **vectors)
    (informes / f"{plec.nom}_s{llavor}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    return llindars


def executa_e0(ctx, plecs, tram) -> None:
    especificacio = regles.carrega()
    assegura_regles_registrades(especificacio)
    taula = carrega_columnes(regles.columnes_necessaries(especificacio))
    comprova_alineacio(ctx.hores, taula, ctx.inici)
    taula = taula.drop("id_transaccio", "timestamp")
    resultats = []
    for i, plec in enumerate(plecs):
        activacions_v = regles.activa(taula[plec.validacio], especificacio)
        inici = time.perf_counter()
        activacions_p = regles.activa(taula[plec.prova], especificacio)
        s_prova = regles.puntua(activacions_p, especificacio)
        info = info_buida()
        info["segons_puntuacio"] = time.perf_counter() - inici
        info["bytes_model"] = len(yaml.safe_dump(especificacio).encode("utf-8"))
        info["signatura_regles"] = especificacio["signatura"]
        s_tram = None
        if i == len(plecs) - 1:
            s_tram = regles.puntua(regles.activa(taula[tram], especificacio), especificacio)
        s_validacio = regles.puntua(activacions_v, especificacio)
        llindars = desa_plec("e0", plec, s_validacio, s_prova, s_tram, info, ctx)
        resultats.append((plec, activacions_v, activacions_p))
        registre.info(
            f"{plec.nom}: alertes al dia del motor binari a la validació "
            f"{(s_validacio > 0).sum() / plec.dies_validacio:.0f} i a la prova "
            f"{(s_prova > 0).sum() / plec.dies_prova:.0f}; llindar de 240 al dia "
            f"{llindars['k240']:.1f}"
        )
    informe_regles(resultats, ctx.y, regles.identificadors(especificacio))


def executa_e1(ctx, plecs, tram, forca: bool) -> None:
    taula = carrega_columnes(logistica.columnes())
    comprova_alineacio(ctx.hores, taula, ctx.inici)
    x = taula.select(logistica.columnes()).to_numpy().astype(np.float32)
    del taula
    gc.collect()
    informes, _ = carpetes("e1")
    for i, plec in enumerate(plecs):
        if (informes / f"{plec.nom}_s0.json").exists() and not forca:
            registre.info(f"{plec.nom}: ja calculat (fes servir --forca per repetir-lo)")
            continue
        registre.info(
            f"{plec.nom}: entrenament {len(plec.entrenament)} files, validació "
            f"{len(plec.validacio)}"
        )
        caixa: dict = {}
        inici = time.perf_counter()
        with mesura_emissions("protocol", caixa):
            r = logistica.tria(
                x[plec.entrenament],
                ctx.y[plec.entrenament],
                x[plec.validacio],
                ctx.y[plec.validacio],
                avis=registre.info,
            )
        segons_entrenament = time.perf_counter() - inici
        inici = time.perf_counter()
        s_prova = logistica.puntua(r["model"], x[plec.prova])
        segons_puntuacio = time.perf_counter() - inici
        s_tram = logistica.puntua(r["model"], x[tram]) if i == len(plecs) - 1 else None
        info = info_buida()
        info.update(
            segons_entrenament=segons_entrenament,
            segons_puntuacio=segons_puntuacio,
            bytes_model=len(pickle.dumps(r["model"])),
            kg_co2=caixa["kg_co2"],
            dispositiu="cpu",
            C=r["C"],
            iteracions=r["iteracions"],
            convergit=bool(r["convergit"]),
            graella=r["graella"],
        )
        llindars = desa_plec("e1", plec, r["s_validacio"], s_prova, s_tram, info, ctx)
        registre.info(
            f"{plec.nom}: C {r['C']:g}, {r['iteracions']} iteracions, convergit {r['convergit']}, "
            f"{segons_entrenament:.0f} s; llindar de 240 al dia {llindars['k240']:.5f}"
        )
        gc.collect()


def executa(arguments: list[str]) -> int:
    """Tasca «bloc5 executa --model e0» o «--model e1»."""
    lector = argparse.ArgumentParser(prog="bloc5 executa")
    lector.add_argument("--model", choices=MODELS, required=True)
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    protocol = protocol_congelat()
    assegura_registrada(regles.DECISIO)
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol)
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    registre.info(
        f"Model {opcions.model}, protocol {ETIQUETA}, {len(plecs)} plecs, capacitat "
        f"{ALERTES_REFERENCIA:.0f} alertes al dia"
    )
    if opcions.model == "e0":
        executa_e0(ctx, plecs, tram)
    else:
        executa_e1(ctx, plecs, tram, opcions.forca)
    return 0
