"""Bloc 8: E6 (l'E5 amb les adaptacions de Multi-GNN) i l'E5 amb el mateix pressupost d'èpoques.

  bloc8 ports       numeració de ports estricta de totes les arestes (data/interim/gnn/ports.npz)
  bloc8 comprova    proves de fuita a la CPU: veïns de sortida i ports contra referències
                    independents, i invariància de la puntuació de l'E6 davant del futur
  bloc8 pilot       durada d'un pas de l'E6 i de l'E5 a la GPU i projecció del cost; sense etiquetes
  bloc8 e6          la graella de D22 a la llavor 0 de cada plec i les llavors 1 a 4
  bloc8 e5b         l'E5 amb la configuració que va triar D21 a cada plec, però amb el límit
                    d'èpoques de l'E6 (model e5b), perquè la comparació entre tots dos tingui el
                    mateix pressupost
  bloc8 paritat-e5b les èpoques que comparteixen l'e5b i l'E5 han de tenir el mateix historial

Pressupost: la regla fixada abans del pilot del Bloc 8a (fins a 16 h, 15 èpoques; de 16 a 30 h,
10 èpoques) va donar una projecció del pitjor cas de 17.9 h, de manera que el límit és de 10 èpoques
per a l'E6 i per a l'e5b.

Les tasques d'entrenament necessiten D22 tancada.
"""

import argparse
import itertools
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

from tfm_aml import missatges
from tfm_aml.models import e5

registre = missatges.obte(__name__)

RUTA_PORTS = e5.CARPETA / "ports.npz"
DECISIO = "D22"
ESPECIFICACIO_D22 = {
    "versio": 1,
    "signatura_d21": e5.signatura(),
    "e6": {
        "model": "gnn_multi.MultiAresta: E5 amb pas invers, identificadors de l'ego, numeració "
        "de ports i actualització de les arestes",
        "fixos": {"veins": [10, 10], "lot": 1024, "maxim_epoques": 10, "paciencia": 3},
        "graella": {
            "pes_positius": [1.0],
            "ocult": [64, 128],
            "taxa": [0.001, 0.003],
            "abandonament": [0.0, 0.2],
        },
    },
    "e5b": {
        "configuracio": "la triada per l'E5 a la llavor 0 de cada plec (D21)",
        "maxim_epoques": 10,
        "paciencia": 3,
    },
    "ports": "ordre de primera aparició de la contrapart; dins del minut, clau splitmix64 de la "
    "fila amb la llavor 20261215; una parella nova del mateix minut rep les contraparts anteriors "
    "més 1",
    "seleccio": "AP de validació del plec a la llavor 0; en cas d'empat, la primera de la graella",
    "llavors": 5,
}


def signatura() -> str:
    from tfm_aml.models import gbdt

    return gbdt.signatura(ESPECIFICACIO_D22)


def configuracions_e6() -> list:
    from tfm_aml.models.gnn import Configuracio

    g, f = ESPECIFICACIO_D22["e6"]["graella"], ESPECIFICACIO_D22["e6"]["fixos"]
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


# Variants que s'entrenen en aquest bloc


@dataclass
class Variant:
    model: str
    arquitectura: object
    dades: Callable
    graella: Optional[Callable]
    configuracio: Callable


def arquitectura_e6():
    from tfm_aml.models import gnn, gnn_multi

    return gnn.Arquitectura(gnn_multi.lot_multi, gnn_multi.fabrica_e6, lot_puntuacio=2048)


def dades_e6(xa, ports_e, ports_s):
    from tfm_aml.models.gnn_multi import DadesMulti

    return DadesMulti.de(xa, ports_e, ports_s)


def configuracio_e5b(plec: str):
    c = e5.configuracio_llavor0(plec)
    f = ESPECIFICACIO_D22["e5b"]
    return replace(c, maxim_epoques=f["maxim_epoques"], paciencia=f["paciencia"])


def configuracio_llavor0(model: str, plec: str):
    from tfm_aml.avaluacio.execucio import carpetes
    from tfm_aml.models.escala import parametres_llavor0
    from tfm_aml.models.gnn import Configuracio

    p = dict(parametres_llavor0(carpetes(model)[0], plec))
    p["veins"] = tuple(p["veins"])
    return Configuracio(**p)


def variants() -> dict:
    from tfm_aml.models import gnn

    return {
        "e6": Variant(
            "e6",
            arquitectura_e6(),
            dades_e6,
            configuracions_e6,
            lambda plec: configuracio_llavor0("e6", plec),
        ),
        "e5b": Variant(
            "e5b",
            gnn.Arquitectura(gnn.lot, gnn.fabrica_e5),
            lambda xa, pe, ps: xa,
            None,
            configuracio_e5b,
        ),
    }


# Ports


def calcula_ports(origen, desti, minut):
    from tfm_aml.models.graf_temporal import ports
    from tfm_aml.variables.gfp import barreja

    return ports(origen, desti, minut, barreja(np.arange(len(minut))))


def carrega_ports(n: int):
    if not RUTA_PORTS.exists():
        raise SystemExit(f"Falta {RUTA_PORTS}: executa abans «bloc8 ports».")
    d = np.load(RUTA_PORTS)
    if len(d["port_entrada"]) != n:
        raise SystemExit("Els ports desats no tenen les mateixes arestes que el graf: refés-los.")
    return d["port_entrada"], d["port_sortida"]


def ports_tasca(arguments: list[str]) -> int:
    """Tasca «bloc8 ports»."""
    argparse.ArgumentParser(prog="bloc8 ports").parse_args(arguments)
    if not e5.RUTA_GRAF.exists():
        raise SystemExit(f"Falta {e5.RUTA_GRAF}: executa abans «bloc7 graf».")
    d = np.load(e5.RUTA_GRAF)
    inici = time.perf_counter()
    pe, ps = calcula_ports(d["origen"], d["desti"], d["minut"])
    np.savez(RUTA_PORTS, port_entrada=pe, port_sortida=ps)
    registre.info(
        f"Ports de {len(pe)} arestes en {time.perf_counter() - inici:.0f} s; port d'entrada 1: "
        f"{(pe == 1).mean():.2%}, mitjana {pe.mean():.1f}, màxim {pe.max()}; port de sortida 1: "
        f"{(ps == 1).mean():.2%}, mitjana {ps.mean():.1f}, màxim {ps.max()}"
    )
    registre.info(f"Escrit: {RUTA_PORTS}")
    return 0


# Comprovacions de fuita


def comprova_sortida(g, mostra: int = 1000) -> int:
    import torch

    from tfm_aml.models.graf_temporal import veins_referencia, veins_sortida

    origen, minut = g.origen.cpu().numpy(), g.minut.cpu().numpy()
    index = np.random.default_rng(2).choice(len(minut), mostra, replace=False)
    nodes = np.concatenate([origen[index], g.desti.cpu().numpy()[index]])
    talls = np.concatenate([minut[index], minut[index]])
    arestes, grau = veins_sortida(g, torch.as_tensor(nodes), torch.as_tensor(talls), 10)
    errors = 0
    for i, (node, tall) in enumerate(zip(nodes, talls, strict=True)):
        esperades, n = veins_referencia(origen, minut, int(node), int(tall), 10)
        errors += int(not np.array_equal(arestes[i].numpy(), esperades) or int(grau[i]) != n)
    return errors


def comprova_ports(origen, desti, minut, pe, ps, mostra: int = 300) -> int:
    from tfm_aml.models.graf_temporal import ports_referencia
    from tfm_aml.variables.gfp import barreja

    clau = barreja(np.arange(len(minut)))
    errors = 0
    for i in np.random.default_rng(3).choice(len(minut), mostra, replace=False):
        errors += int(pe[i] != ports_referencia(desti, origen, minut, clau, int(i)))
        errors += int(ps[i] != ports_referencia(origen, desti, minut, clau, int(i)))
    return errors


def pertorba(origen, desti, minut, xa, tall, objectius, futur: bool, llavor: int = 7):
    """Comptes i atributs canviats a l'atzar del minut tall en endavant (fora dels objectius) o de
    l'hora anterior; els ports es tornen a calcular amb el graf canviat."""
    import torch

    from tfm_aml.models.graf_temporal import construeix

    o, d = origen.copy(), desti.copy()
    tram = (minut >= tall) if futur else (minut < tall) & (minut >= tall - 60)
    tram[objectius] = False
    generador = np.random.default_rng(llavor)
    n_nodes = int(max(origen.max(), desti.max())) + 1
    o[tram] = generador.integers(0, n_nodes, tram.sum())
    d[tram] = generador.integers(0, n_nodes, tram.sum())
    x = xa.clone()
    x[torch.as_tensor(tram)] = torch.as_tensor(
        generador.normal(size=(int(tram.sum()), xa.shape[1])).astype(np.float32)
    )
    pe, ps = calcula_ports(o, d, minut)
    return construeix(o, d, minut, "cpu"), dades_e6(x, pe, ps)


def comprova_invariancia(origen, desti, minut, xa, talls: list[int]) -> list[str]:
    from tfm_aml.models import gnn
    from tfm_aml.models.graf_temporal import construeix

    arq = arquitectura_e6()
    conf = configuracions_e6()[0]
    g = construeix(origen, desti, minut, "cpu")
    pe, ps = calcula_ports(origen, desti, minut)
    d = dades_e6(xa, pe, ps)
    model = arq.fabrica(d, conf, 0, "cpu")
    linies = []
    for tall in talls:
        index = np.flatnonzero(minut == tall)[:1024]
        base = gnn.puntua(model, g, d, index, conf, arq=arq)
        canvis = []
        for futur in (True, False):
            gp, dp = pertorba(origen, desti, minut, xa, tall, index, futur)
            canvis.append(np.abs(gnn.puntua(model, gp, dp, index, conf, arq=arq) - base).max())
        estat = "[OK]" if canvis[0] == 0.0 and canvis[1] > 0.0 else "[ERROR]"
        linies.append(
            f"{estat} Minut {tall}: {len(index)} arestes; canvi màxim si es canvia el futur "
            f"{canvis[0]:.1e} (ha de ser 0), si es canvia l'hora anterior {canvis[1]:.1e} "
            "(ha de ser > 0)"
        )
    return linies


def comprova(arguments: list[str]) -> int:
    """Tasca «bloc8 comprova» (a la CPU, perquè la comparació sigui exacta)."""
    argparse.ArgumentParser(prog="bloc8 comprova").parse_args(arguments)
    torch = e5.torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat

    ctx = construeix_context(amb_variables=False)
    g = e5.carrega_graf(ctx, "cpu")
    origen, desti, minut = (t.numpy() for t in (g.origen, g.desti, g.minut))
    pe, ps = carrega_ports(len(minut))
    resultats = [comprova_sortida(g), comprova_ports(origen, desti, minut, pe, ps)]
    registre.info(
        f"{'[OK]' if resultats[0] == 0 else '[ERROR]'} Veïns i grau de sortida contra la "
        f"referència numpy: {resultats[0]} discrepàncies en 2000 nodes"
    )
    registre.info(
        f"{'[OK]' if resultats[1] == 0 else '[ERROR]'} Ports contra la referència directa: "
        f"{resultats[1]} discrepàncies en 600 ports"
    )
    plec = fes_plecs(ctx.hores, protocol_congelat())[-1]
    x, noms = e5.carrega_grup1(ctx)
    xa = torch.as_tensor(e5.atributs_arestes(x, noms, plec.entrenament))
    talls = [int(np.quantile(minut[plec.prova], q)) for q in (0.1, 0.5, 0.9)]
    linies = comprova_invariancia(origen, desti, minut, xa, talls)
    for linia in linies:
        registre.info(linia)
    correcte = sum(resultats) == 0 and all(lin.startswith("[OK]") for lin in linies)
    return 0 if correcte else 1


# Pilot


def temps_pas(g, dades, y, index, conf, arq, passos: int) -> float:
    import torch

    model = arq.fabrica(dades, conf, 0, g.dispositiu)
    opt = torch.optim.Adam(model.parameters(), lr=conf.taxa)
    perdua = torch.nn.BCEWithLogitsLoss()
    n = conf.lot * (passos + 10)
    objectius = torch.as_tensor(index[:n], device=g.dispositiu)
    etiquetes = torch.as_tensor(y[index[:n]], dtype=torch.float32, device=g.dispositiu)
    for i in range(passos + 10):
        if i == 10:
            torch.cuda.synchronize() if g.dispositiu.type == "cuda" else None
            inici = time.perf_counter()
        trossos = slice(i * conf.lot, (i + 1) * conf.lot)
        valor = perdua(model(arq.fes_lot(g, dades, objectius[trossos], conf)), etiquetes[trossos])
        opt.zero_grad(set_to_none=True)
        valor.backward()
        opt.step()
    if g.dispositiu.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - inici) / passos


def files_per_segon(g, dades, index, conf, arq) -> float:
    from tfm_aml.models import gnn

    model = arq.fabrica(dades, conf, 0, g.dispositiu)
    inici = time.perf_counter()
    gnn.puntua(model, g, dades, index, conf, arq=arq)
    return len(index) / (time.perf_counter() - inici)


def hores(plecs, segons_pas, fps, conf, entrenaments: int) -> float:
    per_plec = [
        conf.maxim_epoques
        * (np.ceil(len(p.entrenament) / conf.lot) * segons_pas + len(p.validacio) / fps)
        for p in plecs
    ]
    return entrenaments * sum(per_plec) / 3600


def mesura(g, dades, ctx, plecs, conf, arq, passos: int) -> tuple[float, float]:
    index = np.random.default_rng(0).permutation(plecs[-1].entrenament)
    segons = temps_pas(g, dades, ctx.y, index, conf, arq, passos)
    fps = files_per_segon(g, dades, plecs[-1].validacio[:100000], conf, arq)
    return segons, fps


def pilot(arguments: list[str]) -> int:
    """Tasca «bloc8 pilot»: la configuració més gran de l'E6 i la de l'E5, al plec F3."""
    lector = argparse.ArgumentParser(prog="bloc8 pilot")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--passos", type=int, default=100)
    opcions = lector.parse_args(arguments)
    torch = e5.torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import protocol_congelat
    from tfm_aml.models import gnn

    disp = e5.dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    g = e5.carrega_graf(ctx, disp)
    x, noms = e5.carrega_grup1(ctx)
    xa = torch.as_tensor(e5.atributs_arestes(x, noms, plecs[-1].entrenament), device=disp)
    pe, ps = carrega_ports(len(ctx.hores))
    conf6 = max(configuracions_e6(), key=lambda c: (c.ocult, c.abandonament))
    s6, f6 = mesura(g, dades_e6(xa, pe, ps), ctx, plecs, conf6, arquitectura_e6(), opcions.passos)
    memoria = torch.cuda.max_memory_allocated() / 2**30 if disp == "cuda" else 0.0
    gran = max(e5.configuracions(), key=lambda c: (c.ocult, -c.abandonament))
    f = ESPECIFICACIO_D22["e5b"]
    conf5 = replace(gran, maxim_epoques=f["maxim_epoques"], paciencia=f["paciencia"])
    s5, f5 = mesura(g, xa, ctx, plecs, conf5, gnn.Arquitectura(gnn.lot, gnn.fabrica_e5), 100)
    registre.info(
        f"E6 (lot {conf6.lot}, ocult {conf6.ocult}): {s6 * 1000:.1f} ms per pas, {f6:.0f} files "
        f"per segon a la puntuació, memòria màxima de la GPU {memoria:.2f} GB"
    )
    registre.info(f"E5 (lot {conf5.lot}, ocult {conf5.ocult}): {s5 * 1000:.1f} ms per pas")
    h_graella = hores(plecs, s6, f6, conf6, len(configuracions_e6()))
    h_llavors = hores(plecs, s6, f6, conf6, 4)
    h_e5 = hores(plecs, s5, f5, conf5, 5)
    registre.info(
        f"Projecció en el pitjor cas ({conf6.maxim_epoques} èpoques sempre): graella de l'E6 "
        f"{h_graella:.1f} h, llavors 1 a 4 de l'E6 {h_llavors:.1f} h, e5b "
        f"{h_e5:.1f} h, total {h_graella + h_llavors + h_e5:.1f} h"
    )
    return 0


# Entrenament


def entrena_plec(variant: Variant, g, dades, ctx, plec, llavor: int, avis) -> tuple:
    from tfm_aml.models import gnn

    if variant.graella is not None and llavor == 0:
        millor, files = None, []
        for i, conf in enumerate(variant.graella()):
            avis(f"    configuració {i}: {e5.conf_text(conf)}")
            r = gnn.entrena(
                g,
                dades,
                ctx.y,
                plec.entrenament,
                plec.validacio,
                conf,
                0,
                avis,
                variant.arquitectura,
            )
            files.append({"configuracio": i, **fila(conf, r)})
            if millor is None or r["ap_validacio"] > millor["r"]["ap_validacio"]:
                millor = {"i": i, "conf": conf, "r": r}
        e5.desa_proves_model(files, variant.model, plec.nom)
        extra = {
            "proves": len(files),
            "millor_prova": millor["i"],
            "ap_partida": files[0]["ap_validacio"],
        }
        return millor["conf"], millor["r"], extra
    conf = variant.configuracio(plec.nom)
    r = gnn.entrena(
        g, dades, ctx.y, plec.entrenament, plec.validacio, conf, llavor, avis, variant.arquitectura
    )
    return conf, r, {"proves": 0, "millor_prova": -1, "ap_partida": float("nan")}


def fila(conf, r) -> dict:
    return {
        "pes_positius": conf.pes_positius,
        "ocult": conf.ocult,
        "taxa": conf.taxa,
        "abandonament": conf.abandonament,
        "ap_validacio": r["ap_validacio"],
        "epoca": r["epoca"],
        "segons": r["segons"],
    }


def executa_plec(variant: Variant, g, dades, ctx, plec, llavor: int, tram, avis) -> tuple:
    from tfm_aml.avaluacio.execucio import info_buida
    from tfm_aml.energia import mesura_emissions
    from tfm_aml.models import gnn
    from tfm_aml.models.linies_base import desa_plec

    caixa: dict = {}
    with mesura_emissions("protocol", caixa):
        conf, r, extra = entrena_plec(variant, g, dades, ctx, plec, llavor, avis)
    arq = variant.arquitectura
    inici = time.perf_counter()
    s_prova = gnn.puntua(r["model"], g, dades, plec.prova, conf, arq=arq)
    segons_puntuacio = time.perf_counter() - inici
    s_tram = gnn.puntua(r["model"], g, dades, tram, conf, arq=arq) if tram is not None else None
    info = info_buida()
    parametres = asdict(conf)
    parametres["veins"] = list(parametres["veins"])
    info.update(
        segons_entrenament=r["segons"],
        segons_puntuacio=segons_puntuacio,
        bytes_model=gnn.bytes_model(r["model"]),
        kg_co2=caixa["kg_co2"],
        n_arbres=r["epoca"],
        epoques=r["epoca"],
        dispositiu=str(g.dispositiu),
        parametres=parametres,
        ap_validacio=r["ap_validacio"],
        historial=r["historial"],
        podades=0,
        signatura_d22=signatura(),
        **extra,
    )
    llindars = desa_plec(variant.model, plec, r["s_validacio"], s_prova, s_tram, info, ctx, llavor)
    return llindars, info


def executa(variant: Variant, ctx, plecs, llavors: int, disp: str, forca: bool) -> None:
    import torch

    from tfm_aml.avaluacio.execucio import carpetes

    g = e5.carrega_graf(ctx, disp)
    x, noms = e5.carrega_grup1(ctx)
    pe, ps = carrega_ports(len(ctx.hores))
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    informes = carpetes(variant.model)[0]
    for llavor in range(llavors):
        for plec in plecs:
            if (informes / f"{plec.nom}_s{llavor}.json").exists() and not forca:
                registre.info(f"{plec.nom} llavor {llavor}: ja calculat")
                continue
            registre.info(
                f"{plec.nom} llavor {llavor}: entrenament {len(plec.entrenament)} files, validació "
                f"{len(plec.validacio)}"
            )
            xa = torch.as_tensor(e5.atributs_arestes(x, noms, plec.entrenament), device=disp)
            dades = variant.dades(xa, pe, ps)
            ultim = plec is plecs[-1]
            llindars, info = executa_plec(
                variant, g, dades, ctx, plec, llavor, tram if ultim else None, registre.info
            )
            registre.info(
                f"{plec.nom} llavor {llavor}: època {info['epoques']}, AP de validació "
                f"{info['ap_validacio']:.4f}, {info['segons_entrenament']:.0f} s; llindar de 240 "
                f"al dia {llindars['k240']:.5f}"
            )
            del xa, dades
            if disp == "cuda":
                torch.cuda.empty_cache()


def entrena_tasca(nom: str, arguments: list[str]) -> int:
    lector = argparse.ArgumentParser(prog=f"bloc8 {nom.replace('_', '-')}")
    lector.add_argument("--llavors", type=int, default=5)
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    e5.torch_o_surt()
    from tfm_aml.avaluacio.context import construeix_context
    from tfm_aml.avaluacio.plecs import fes_plecs
    from tfm_aml.avaluacio.protocol import ETIQUETA, protocol_congelat
    from tfm_aml.models import gnn
    from tfm_aml.models.escala import assegura_especificacio

    assegura_especificacio(DECISIO, signatura())
    disp = e5.dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol_congelat())
    variant = variants()[nom]
    registre.info(f"Model {nom}, protocol {ETIQUETA}, {opcions.llavors} llavors, {disp}")
    inici = time.perf_counter()
    executa(variant, ctx, plecs, opcions.llavors, disp, opcions.forca)
    registre.info(f"Temps total: {time.perf_counter() - inici:.0f} s")
    return 0


def e6(arguments: list[str]) -> int:
    """Tasca «bloc8 e6»."""
    return entrena_tasca("e6", arguments)


def e5b(arguments: list[str]) -> int:
    """Tasca «bloc8 e5b»."""
    return entrena_tasca("e5b", arguments)


# Paritat de l'e5b amb l'E5


def compara_historials(antic: list[dict], nou: list[dict]) -> float:
    """Diferència relativa màxima de la pèrdua i l'AP de validació a les èpoques comunes."""
    if len(nou) < len(antic):
        return float("inf")
    pitjor = 0.0
    for a, b in zip(antic, nou[: len(antic)], strict=True):
        for clau in ("perdua", "ap_validacio"):
            pitjor = max(pitjor, abs(a[clau] - b[clau]) / max(abs(a[clau]), 1e-12))
    return pitjor


def paritat_e5b(arguments: list[str]) -> int:
    """Tasca «bloc8 paritat-e5b» (R1 de D0: reals a 1e-9 relatiu)."""
    import json

    from tfm_aml.avaluacio.execucio import carpetes

    argparse.ArgumentParser(prog="bloc8 paritat-e5b").parse_args(arguments)
    antic, nou = carpetes("e5")[0], carpetes("e5b")[0]
    errors = 0
    for fitxer in sorted(antic.glob("F*_s*.json")):
        if not (nou / fitxer.name).exists():
            raise SystemExit(f"Falta {nou / fitxer.name}: executa abans «bloc8 e5b».")
        a = json.loads(fitxer.read_text(encoding="utf-8"))["historial"]
        b = json.loads((nou / fitxer.name).read_text(encoding="utf-8"))["historial"]
        diferencia = compara_historials(a, b)
        estat = "[OK]" if diferencia <= 1e-9 else "[ERROR]"
        errors += estat != "[OK]"
        registre.info(
            f"{estat} {fitxer.stem}: {len(a)} èpoques comunes, diferència relativa màxima "
            f"{diferencia:.1e}"
        )
    return 1 if errors else 0
