"""Bloc 7: E5 (GraphSAGE amb atributs d'aresta sobre el graf temporal estricte).

  bloc7 entorn          versió de torch, GPU i memòria disponibles
  bloc7 graf            codifica els comptes i desa data/interim/gnn/graf.npz amb un resum
  bloc7 comprova-graf   proves de fuita amb les dades reals: referència independent del mostreig i
                        invariància davant de qualsevol canvi del minut objectiu en endavant
  bloc7 pilot           durada d'un pas d'entrenament i de la puntuació a la GPU i projecció del
                        cost de la graella; no calcula cap mètrica amb etiquetes
  bloc7 e5              la graella de D21 a la llavor 0 de cada plec i les llavors 1 a 4 amb la
                        configuració triada (necessita D21 tancada)

Les sortides de «bloc7 e5» tenen el format del Bloc 3c i les llegeix «bloc3 informe-protocol».
"""

import argparse
import itertools
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_DADES_INTERMEDIES

registre = missatges.obte(__name__)

CARPETA = RUTA_DADES_INTERMEDIES / "gnn"
RUTA_GRAF = CARPETA / "graf.npz"
MODEL = "e5"
DECISIO = "D21"
ESPECIFICACIO_D21 = {
    "versio": 1,
    "model": "E5, GraphSAGE de dues capes amb mitjana i atributs d'aresta (gnn.SageAresta)",
    "graf": "arestes d'entrada de la finestra [m - 1440, m) minuts; mai el mateix minut",
    "mostreig": "els 10 veïns d'entrada més recents a cada capa (determinista)",
    "atributs_node": "log1p dels graus d'entrada i de sortida a la finestra, dividit per 5",
    "atributs_aresta": "grup 1 (numèriques estandarditzades, indicadors de format i de moneda) i "
    "antiguitat relativa",
    "fixos": {"veins": [10, 10], "lot": 2048, "maxim_epoques": 8, "paciencia": 2},
    "graella": {
        "pes_positius": [1.0, 6.0],
        "ocult": [64, 128],
        "taxa": [0.001, 0.003],
        "abandonament": [0.0, 0.2],
    },
    "seleccio": "AP de validació del plec a la llavor 0; en cas d'empat, la primera de la graella",
    "llavors": 5,
    "optimitzador": "Adam sense decaïment de pesos",
}


def torch_o_surt():
    try:
        import torch
    except ImportError as error:
        raise SystemExit(
            "Falta torch. Instal·la'l amb l'ordre de requirements-gnn.txt (versió amb CUDA)."
        ) from error
    return torch


def dispositiu(demanat: str) -> str:
    """Comprova el dispositiu. A la GPU, cuBLAS ha de ser determinista abans del primer càlcul."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = torch_o_surt()
    if demanat == "cuda" and not torch.cuda.is_available():
        raise SystemExit("No hi ha cap GPU CUDA visible per a torch; fes servir --dispositiu cpu.")
    return demanat


def configuracions() -> list:
    from tfm_aml.models.gnn import Configuracio

    g = ESPECIFICACIO_D21["graella"]
    f = ESPECIFICACIO_D21["fixos"]
    claus = ("pes_positius", "ocult", "taxa", "abandonament")
    return [
        Configuracio(
            **dict(zip(claus, valors, strict=True)),
            veins=tuple(f["veins"]),
            lot=f["lot"],
            maxim_epoques=f["maxim_epoques"],
            paciencia=f["paciencia"],
        )
        for valors in itertools.product(*(g[c] for c in claus))
    ]


def signatura() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D21)


# Entorn


def entorn(arguments: list[str]) -> int:
    """Tasca «bloc7 entorn»."""
    argparse.ArgumentParser(prog="bloc7 entorn").parse_args(arguments)
    torch = torch_o_surt()
    registre.info(f"torch {torch.__version__}, CUDA de compilació {torch.version.cuda}")
    if not torch.cuda.is_available():
        registre.info("[AVÍS] torch no veu cap GPU: el Bloc 7 funcionaria a la CPU, molt més lent.")
        return 1
    p = torch.cuda.get_device_properties(0)
    lliure, total = torch.cuda.mem_get_info()
    registre.info(
        f"[OK] GPU {p.name}, capacitat {p.major}.{p.minor}, memòria {total / 2**30:.1f} GB "
        f"({lliure / 2**30:.1f} GB lliures)"
    )
    x = torch.randn(1024, 1024, device="cuda")
    registre.info(f"[OK] Producte de prova a la GPU: {float((x @ x).sum()):.1f}")
    return 0


# Graf


def comptes_i_minuts(ctx) -> dict:
    """Codis dels comptes (ordre alfabètic) i minut de cada transacció, alineats amb el context."""
    from tfm_aml.models.linies_base import carrega_columnes, comprova_alineacio

    taula = carrega_columnes(["compte_origen", "compte_desti"])
    comprova_alineacio(ctx.hores, taula, ctx.inici)
    noms = pl.concat([taula["compte_origen"], taula["compte_desti"]]).unique().sort()
    codis = dict(zip(noms.to_list(), range(len(noms)), strict=True))
    minut = ((taula["timestamp"] - ctx.inici).dt.total_seconds() // 60).to_numpy()
    return {
        "origen": taula["compte_origen"].replace_strict(codis).to_numpy().astype(np.int64),
        "desti": taula["compte_desti"].replace_strict(codis).to_numpy().astype(np.int64),
        "minut": minut.astype(np.int64),
        "n_nodes": len(noms),
    }


def carrega_graf(ctx, dispositiu_graf: str):
    from tfm_aml.models.graf_temporal import construeix

    if not RUTA_GRAF.exists():
        raise SystemExit(f"Falta {RUTA_GRAF}: executa abans «bloc7 graf».")
    d = np.load(RUTA_GRAF)
    if len(d["minut"]) != len(ctx.hores):
        raise SystemExit("El graf desat no té les mateixes transaccions que el context: refés-lo.")
    if not np.allclose(d["minut"], np.floor(ctx.hores * 60 + 1e-6)):
        raise SystemExit("Els minuts del graf desat no coincideixen amb els del context.")
    return construeix(d["origen"], d["desti"], d["minut"], dispositiu_graf)


def resum_veinatge(g, ctx, mostra: int = 200000) -> list[str]:
    import torch

    from tfm_aml.models.graf_temporal import graus

    generador = np.random.default_rng(0)
    candidates = np.flatnonzero(ctx.univers)
    index = np.sort(generador.choice(candidates, min(mostra, len(candidates)), replace=False))
    objectius = torch.as_tensor(index, device=g.dispositiu)
    m = g.minut[objectius]
    linies = []
    for nom, node in (("origen", g.origen[objectius]), ("destí", g.desti[objectius])):
        entrada, sortida = graus(g, node, m)
        e = entrada.cpu().numpy()
        linies.append(
            f"Compte {nom}: grau d'entrada mitjà {e.mean():.2f}, sense cap entrada "
            f"{(e == 0).mean():.2%}, més de 10 entrades (truncat) {(e > 10).mean():.2%}; grau "
            f"de sortida mitjà {sortida.float().mean().item():.2f}"
        )
    return linies


def graf(arguments: list[str]) -> int:
    """Tasca «bloc7 graf»."""
    argparse.ArgumentParser(prog="bloc7 graf").parse_args(arguments)
    torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.models.graf_temporal import construeix

    ctx = construeix_context(amb_variables=False)
    d = comptes_i_minuts(ctx)
    CARPETA.mkdir(parents=True, exist_ok=True)
    np.savez(RUTA_GRAF, origen=d["origen"], desti=d["desti"], minut=d["minut"])
    g = construeix(d["origen"], d["desti"], d["minut"])
    registre.info(
        f"Arestes: {len(d['minut'])}, comptes: {d['n_nodes']}, minuts: {int(d['minut'].max()) + 1}"
    )
    for linia in resum_veinatge(g, ctx):
        registre.info(linia)
    registre.info(f"Escrit: {RUTA_GRAF}")
    return 0


# Atributs de les arestes


def atributs_arestes(x: np.ndarray, noms: list[str], index_e: np.ndarray) -> np.ndarray:
    """Grup 1 preparat com a l'E1, ajustat només amb les files d'entrenament del plec."""
    from tfm_aml.models.logistica import BINARIES, CATEGORIQUES, NUMERIQUES

    blocs = []
    for nom in NUMERIQUES:
        c = x[:, noms.index(nom)].astype(np.float64)
        e = c[index_e]
        mediana = float(np.nanmedian(e))
        c = np.where(np.isnan(c), mediana, c)
        e = c[index_e]
        blocs.append(((c - e.mean()) / max(e.std(), 1e-6))[:, None])
    for nom in BINARIES:
        blocs.append(np.nan_to_num(x[:, [noms.index(nom)]].astype(np.float64)))
    for nom in CATEGORIQUES:
        c = np.nan_to_num(x[:, noms.index(nom)], nan=-1).astype(np.int64)
        for valor in np.unique(c[index_e]):
            blocs.append((c == valor).astype(np.float64)[:, None])
    return np.ascontiguousarray(np.hstack(blocs).astype(np.float32))


def carrega_grup1(ctx) -> tuple[np.ndarray, list[str]]:
    from tfm_aml.models.escala import carrega_matriu
    from tfm_aml.models.logistica import columnes

    noms = columnes()
    return carrega_matriu(noms, ctx), noms


# Comprovacions de fuita


def comprova_referencia(g, mostra: int = 1000) -> int:
    """Compara el mostreig i els graus amb la referència numpy per a una mostra de nodes."""
    import torch

    from tfm_aml.models.graf_temporal import graus, veins_entrada, veins_referencia

    origen, desti, minut = (t.cpu().numpy() for t in (g.origen, g.desti, g.minut))
    generador = np.random.default_rng(1)
    index = generador.choice(len(minut), mostra, replace=False)
    nodes = np.concatenate([origen[index], desti[index]])
    talls = np.concatenate([minut[index], minut[index]])
    tn = torch.as_tensor(nodes, device=g.dispositiu)
    tt = torch.as_tensor(talls, device=g.dispositiu)
    arestes, grau = veins_entrada(g, tn, tt, 10)
    _, sortida = graus(g, tn, tt)
    arestes, grau, sortida = (a.cpu().numpy() for a in (arestes, grau, sortida))
    errors = 0
    for i, (node, tall) in enumerate(zip(nodes, talls, strict=True)):
        esperades, n = veins_referencia(desti, minut, int(node), int(tall), 10)
        n_sortida = veins_referencia(origen, minut, int(node), int(tall), 0)[1]
        errors += int(
            not np.array_equal(arestes[i], esperades) or grau[i] != n or sortida[i] != n_sortida
        )
    return errors


def pertorba(g, xa, tall: int, objectius: np.ndarray, futur: bool, llavor: int = 7):
    """Còpia del graf amb els comptes i els atributs d'un tram d'arestes canviats a l'atzar: les del
    minut tall en endavant llevat de les objectiu (futur), o les de l'hora anterior (control)."""
    import torch

    from tfm_aml.models.graf_temporal import construeix

    origen, desti, minut = (t.cpu().numpy().copy() for t in (g.origen, g.desti, g.minut))
    tram = (minut >= tall) if futur else (minut < tall) & (minut >= tall - 60)
    tram[objectius] = False
    generador = np.random.default_rng(llavor)
    origen[tram] = generador.integers(0, g.n_nodes, tram.sum())
    desti[tram] = generador.integers(0, g.n_nodes, tram.sum())
    x = xa.clone()
    x[torch.as_tensor(tram)] = torch.as_tensor(
        generador.normal(size=(int(tram.sum()), xa.shape[1])).astype(np.float32)
    )
    return construeix(origen, desti, minut, "cpu"), x


def comprova_invariancia(g, xa, talls: list[int]) -> list[str]:
    """La puntuació d'una aresta del minut m no ha de canviar si es canvia tot el que passa del
    minut m en endavant (fora de les mateixes arestes objectiu), i sí que ha de canviar si es canvia
    l'hora anterior."""
    from tfm_aml.models import gnn

    conf = gnn.Configuracio()
    model = gnn.nou_model(xa.shape[1], conf, 0, "cpu")
    minut = g.minut.numpy()
    linies = []
    for tall in talls:
        index = np.flatnonzero(minut == tall)[:2048]
        base = gnn.puntua(model, g, xa, index, conf)
        gf, xf = pertorba(g, xa, tall, index, futur=True)
        futur = np.abs(gnn.puntua(model, gf, xf, index, conf) - base).max()
        gp, xp = pertorba(g, xa, tall, index, futur=False)
        passat = np.abs(gnn.puntua(model, gp, xp, index, conf) - base).max()
        estat = "[OK]" if futur == 0.0 and passat > 0.0 else "[ERROR]"
        linies.append(
            f"{estat} Minut {tall}: {len(index)} arestes; canvi màxim si es canvia el futur "
            f"{futur:.1e} (ha de ser 0), si es canvia l'hora anterior {passat:.1e} (ha de ser > 0)"
        )
    return linies


def comprova_graf(arguments: list[str]) -> int:
    """Tasca «bloc7 comprova-graf» (a la CPU, perquè la comparació sigui exacta)."""
    argparse.ArgumentParser(prog="bloc7 comprova-graf").parse_args(arguments)
    torch = torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat

    ctx = construeix_context(amb_variables=False)
    g = carrega_graf(ctx, "cpu")
    errors = comprova_referencia(g)
    registre.info(
        f"{'[OK]' if errors == 0 else '[ERROR]'} Mostreig i graus contra la referència numpy: "
        f"{errors} discrepàncies en 2000 nodes"
    )
    plec = fes_plecs(ctx.hores, protocol_congelat())[-1]
    x, noms = carrega_grup1(ctx)
    xa = torch.as_tensor(atributs_arestes(x, noms, plec.entrenament))
    minuts = g.minut.numpy()[plec.prova]
    talls = [int(np.quantile(minuts, q)) for q in (0.1, 0.5, 0.9)]
    linies = comprova_invariancia(g, xa, talls)
    for linia in linies:
        registre.info(linia)
    return 0 if errors == 0 and all(lin.startswith("[OK]") for lin in linies) else 1


# Pilot


def temps_pas(g, xa, y, index, conf, passos: int) -> float:
    import torch

    from tfm_aml.models import gnn

    model = gnn.nou_model(xa.shape[1], conf, 0, g.dispositiu)
    opt = torch.optim.Adam(model.parameters(), lr=conf.taxa)
    perdua = torch.nn.BCEWithLogitsLoss()
    objectius = torch.as_tensor(index[: conf.lot * (passos + 10)], device=g.dispositiu)
    etiquetes = torch.as_tensor(
        y[index[: len(objectius)]], dtype=torch.float32, device=g.dispositiu
    )
    for i in range(passos + 10):
        if i == 10:
            torch.cuda.synchronize() if g.dispositiu.type == "cuda" else None
            inici = time.perf_counter()
        b = gnn.lot(g, xa, objectius[i * conf.lot : (i + 1) * conf.lot], conf)
        valor = perdua(model(b), etiquetes[i * conf.lot : (i + 1) * conf.lot])
        opt.zero_grad(set_to_none=True)
        valor.backward()
        opt.step()
    if g.dispositiu.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - inici) / passos


def projeccio(plecs, segons_pas: float, files_per_segon: float, conf) -> dict:
    """Hores en el pitjor cas (totes les èpoques) de la graella i de les quatre llavors més."""
    n_conf = len(configuracions())
    per_plec = []
    for p in plecs:
        passos = int(np.ceil(len(p.entrenament) / conf.lot))
        puntuacio = (len(p.validacio)) / files_per_segon
        per_plec.append(conf.maxim_epoques * (passos * segons_pas + puntuacio))
    graella = n_conf * sum(per_plec) / 3600
    llavors = 4 * sum(per_plec) / 3600
    return {"graella": graella, "llavors": llavors, "total": graella + llavors}


def pilot(arguments: list[str]) -> int:
    """Tasca «bloc7 pilot»: mesura amb la configuració més gran de la graella al plec F3."""
    lector = argparse.ArgumentParser(prog="bloc7 pilot")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--passos", type=int, default=200)
    opcions = lector.parse_args(arguments)
    torch = torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat
    from tfm_aml.models import gnn

    disp = dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    g = carrega_graf(ctx, disp)
    x, noms = carrega_grup1(ctx)
    xa = torch.as_tensor(atributs_arestes(x, noms, plecs[-1].entrenament), device=disp)
    conf = max(configuracions(), key=lambda c: (c.ocult, c.abandonament))
    index = np.random.default_rng(0).permutation(plecs[-1].entrenament)
    segons = temps_pas(g, xa, ctx.y, index, conf, opcions.passos)
    model = gnn.nou_model(xa.shape[1], conf, 0, disp)
    inici = time.perf_counter()
    gnn.puntua(model, g, xa, plecs[-1].validacio[:200000], conf)
    files_per_segon = min(200000, len(plecs[-1].validacio)) / (time.perf_counter() - inici)
    registre.info(
        f"Pas d'entrenament (lot {conf.lot}, ocult {conf.ocult}): {segons * 1000:.1f} ms; "
        f"puntuació: {files_per_segon:.0f} files per segon; {xa.shape[1]} atributs d'aresta"
    )
    if disp == "cuda":
        registre.info(
            f"Memòria màxima de la GPU: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
        )
    p = projeccio(plecs, segons, files_per_segon, conf)
    registre.info(
        f"Projecció en el pitjor cas ({conf.maxim_epoques} èpoques sempre): graella de "
        f"{len(configuracions())} configuracions {p['graella']:.1f} h, llavors 1 a 4 "
        f"{p['llavors']:.1f} h, total {p['total']:.1f} h"
    )
    return 0


# Entrenament de l'E5


def desa_graella(files: list[dict], plec: str) -> Path:
    return desa_proves_model(files, MODEL, plec)


def desa_proves_model(files: list[dict], model: str, plec: str) -> Path:
    from tfm_aml.models.escala import desa_proves

    return desa_proves(files, model, plec)


def cerca(g, xa, ctx, plec, avis) -> tuple[dict, list[dict]]:
    """Totes les configuracions a la llavor 0; es queda la de més AP de validació."""
    from tfm_aml.models import gnn

    millor, files = None, []
    for i, conf in enumerate(configuracions()):
        avis(f"    configuració {i}: {conf_text(conf)}")
        r = gnn.entrena(g, xa, ctx.y, plec.entrenament, plec.validacio, conf, 0, avis)
        files.append(
            {
                "configuracio": i,
                "pes_positius": conf.pes_positius,
                "ocult": conf.ocult,
                "taxa": conf.taxa,
                "abandonament": conf.abandonament,
                "ap_validacio": r["ap_validacio"],
                "epoca": r["epoca"],
                "segons": r["segons"],
            }
        )
        if millor is None or r["ap_validacio"] > millor["r"]["ap_validacio"]:
            millor = {"i": i, "conf": conf, "r": r}
        else:
            del r
    return millor, files


def parametres(conf) -> dict:
    p = asdict(conf)
    p["veins"] = list(p["veins"])
    return p


def conf_text(conf) -> str:
    return (
        f"pes {conf.pes_positius:g}, ocult {conf.ocult}, taxa {conf.taxa:g}, abandonament "
        f"{conf.abandonament:g}"
    )


def configuracio_llavor0(plec: str):
    from tfm_aml.avaluacio.execucio import carpetes
    from tfm_aml.models.escala import parametres_llavor0
    from tfm_aml.models.gnn import Configuracio

    p = dict(parametres_llavor0(carpetes(MODEL)[0], plec))
    p["veins"] = tuple(p["veins"])
    return Configuracio(**p)


def entrena_plec(g, xa, ctx, plec, llavor: int, avis) -> tuple:
    from tfm_aml.models import gnn

    if llavor == 0:
        millor, files = cerca(g, xa, ctx, plec, avis)
        desa_graella(files, plec.nom)
        primera = files[0]["ap_validacio"]
        return (
            millor["conf"],
            millor["r"],
            {"proves": len(files), "millor_prova": millor["i"], "ap_partida": primera},
        )
    conf = configuracio_llavor0(plec.nom)
    r = gnn.entrena(g, xa, ctx.y, plec.entrenament, plec.validacio, conf, llavor, avis)
    return conf, r, {"proves": 0, "millor_prova": -1, "ap_partida": float("nan")}


def executa_plec(g, xa, ctx, plec, llavor: int, tram, avis) -> tuple:
    """Entrena (amb la graella a la llavor 0), puntua la prova i el tram i desa el plec."""
    from tfm_aml.avaluacio.execucio import info_buida
    from tfm_aml.energia import mesura_emissions
    from tfm_aml.models import gnn
    from tfm_aml.models.linies_base import desa_plec

    caixa: dict = {}
    with mesura_emissions("protocol", caixa):
        conf, r, extra = entrena_plec(g, xa, ctx, plec, llavor, avis)
    inici = time.perf_counter()
    s_prova = gnn.puntua(r["model"], g, xa, plec.prova, conf)
    segons_puntuacio = time.perf_counter() - inici
    s_tram = gnn.puntua(r["model"], g, xa, tram, conf) if tram is not None else None
    info = info_buida()
    info.update(
        segons_entrenament=r["segons"],
        segons_puntuacio=segons_puntuacio,
        bytes_model=gnn.bytes_model(r["model"]),
        kg_co2=caixa["kg_co2"],
        n_arbres=r["epoca"],
        epoques=r["epoca"],
        dispositiu=str(g.dispositiu),
        parametres=parametres(conf),
        ap_validacio=r["ap_validacio"],
        historial=r["historial"],
        podades=0,
        signatura_d21=signatura(),
        n_atributs_aresta=int(xa.shape[1]),
        **extra,
    )
    llindars = desa_plec(MODEL, plec, r["s_validacio"], s_prova, s_tram, info, ctx, llavor)
    return llindars, info


def executa(ctx, plecs, llavors: int, disp: str, forca: bool) -> None:
    import torch

    from tfm_aml.avaluacio.execucio import carpetes

    g = carrega_graf(ctx, disp)
    x, noms = carrega_grup1(ctx)
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    informes = carpetes(MODEL)[0]
    for llavor in range(llavors):
        for plec in plecs:
            if (informes / f"{plec.nom}_s{llavor}.json").exists() and not forca:
                registre.info(f"{plec.nom} llavor {llavor}: ja calculat")
                continue
            registre.info(
                f"{plec.nom} llavor {llavor}: entrenament {len(plec.entrenament)} files, validació "
                f"{len(plec.validacio)}"
            )
            xa = torch.as_tensor(atributs_arestes(x, noms, plec.entrenament), device=disp)
            ultim = plec is plecs[-1]
            llindars, info = executa_plec(
                g, xa, ctx, plec, llavor, tram if ultim else None, registre.info
            )
            registre.info(
                f"{plec.nom} llavor {llavor}: època {info['epoques']}, AP de validació "
                f"{info['ap_validacio']:.4f}, {info['segons_entrenament']:.0f} s; llindar de 240 "
                f"al dia {llindars['k240']:.5f}"
            )
            del xa
            if disp == "cuda":
                torch.cuda.empty_cache()


def e5(arguments: list[str]) -> int:
    """Tasca «bloc7 e5»."""
    lector = argparse.ArgumentParser(prog="bloc7 e5")
    lector.add_argument("--llavors", type=int, default=5)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import ETIQUETA, protocol_congelat
    from tfm_aml.models import gnn
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    disp = dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    registre.info(
        f"Model {MODEL}, protocol {ETIQUETA}, {len(configuracions())} configuracions, "
        f"{opcions.llavors} llavors, {disp}"
    )
    inici = time.perf_counter()
    executa(ctx, plecs, opcions.llavors, disp, opcions.forca)
    registre.info(f"Temps total: {time.perf_counter() - inici:.0f} s")
    return 0
