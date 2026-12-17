"""Bloc 9 (D25): reconstrucció de l'E5 i l'E6 de la llavor 0, per explicar-los i servir-los.

A l'escala no es van desar els pesos de les GNN. Aquí es tornen a entrenar a cada plec amb la
configuració que va triar la graella a la llavor 0, la mateixa llavor i els algorismes
deterministes. Les puntuacions de prova han de coincidir amb les desades (diferència màxima 1e-6)
i l'època triada ha de ser la mateixa; si no, la tasca s'atura sense desar res. Els pesos es desen
a data/processed/gnn/<model>/<plec>_s0.pt amb la configuració, i cada càrrega torna a comprovar la
paritat de les puntuacions de prova.

  bloc9 reconstrueix   E5 i E6 (o --models), llavor 0, tres plecs; --forca torna a entrenar
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from tfm_aml import missatges
from tfm_aml.configuracio import RUTA_DADES_PROCESSADES

registre = missatges.obte(__name__)

MODELS_GNN = ("e5", "e6")
TOLERANCIA = 1e-6
RUTA_MODELS_GNN = RUTA_DADES_PROCESSADES / "gnn"


@dataclass
class Entorn:
    """Tot el que cal per puntuar una GNN en un plec."""

    model: str
    g: Any
    dades: Any
    conf: Any
    arq: Any
    xa: Any


def arquitectura(model: str):
    from tfm_aml.models import e6, gnn

    if model == "e5":
        return gnn.Arquitectura(gnn.lot, gnn.fabrica_e5)
    if model == "e6":
        return e6.arquitectura_e6()
    raise ValueError(f"Model desconegut: {model}")


def configuracio(model: str, plec: str):
    from tfm_aml.models import e5, e6

    return e5.configuracio_llavor0(plec) if model == "e5" else e6.configuracio_llavor0("e6", plec)


def recursos(ctx, disp: str, models) -> dict:
    """Graf, grup 1 i, si cal, ports: comuns a tots els plecs."""
    from tfm_aml.models import e5, e6

    g = e5.carrega_graf(ctx, disp)
    x, noms = e5.carrega_grup1(ctx)
    ports = e6.carrega_ports(len(ctx.hores)) if "e6" in models else None
    return {"g": g, "x": x, "noms": noms, "ports": ports, "disp": disp}


def entorn(model: str, rec: dict, plec) -> Entorn:
    import torch

    from tfm_aml.models import e5, e6

    xa = torch.as_tensor(
        e5.atributs_arestes(rec["x"], rec["noms"], plec.entrenament), device=rec["disp"]
    )
    dades = xa if model == "e5" else e6.dades_e6(xa, *rec["ports"])
    return Entorn(model, rec["g"], dades, configuracio(model, plec.nom), arquitectura(model), xa)


def puntuacions_desades(model: str, plec: str) -> np.ndarray:
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA

    return np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model / f"{plec}_s0.npz")["prova"]


def epoca_desada(model: str, plec: str) -> int:
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    ruta = RUTA_INFORMES_PROTOCOL / ETIQUETA / model / f"{plec}_s0.json"
    return int(json.loads(ruta.read_text(encoding="utf-8"))["epoques"])


def logits(xarxa, ent: Entorn, index: np.ndarray) -> np.ndarray:
    """Logits (abans de la sigmoide) de les arestes demanades, en l'ordre donat."""
    import torch

    xarxa.eval()
    sortides = []
    objectius = torch.as_tensor(index, dtype=torch.int64, device=ent.g.dispositiu)
    with torch.no_grad():
        for inici in range(0, len(objectius), ent.arq.lot_puntuacio):
            b = ent.arq.fes_lot(
                ent.g, ent.dades, objectius[inici : inici + ent.arq.lot_puntuacio], ent.conf
            )
            sortides.append(xarxa(b).float().cpu())
    return torch.cat(sortides).numpy() if sortides else np.zeros(0, np.float32)


def diferencia(lg: np.ndarray, desades: np.ndarray) -> float:
    """Diferència màxima entre les probabilitats dels logits i les desades (mateix càlcul que
    gnn.puntua: sigmoide en float32)."""
    import torch

    p = torch.sigmoid(torch.as_tensor(lg, dtype=torch.float32)).numpy()
    return float(np.max(np.abs(p - desades))) if len(p) else 0.0


def ruta_model(model: str, plec: str):
    return RUTA_MODELS_GNN / model / f"{plec}_s0.pt"


def reconstrueix_plec(model: str, rec: dict, ctx, plec) -> dict:
    from tfm_aml.models import gnn

    ent = entorn(model, rec, plec)
    r = gnn.entrena(
        ent.g,
        ent.dades,
        ctx.y,
        plec.entrenament,
        plec.validacio,
        ent.conf,
        0,
        registre.info,
        ent.arq,
    )
    dif = diferencia(logits(r["model"], ent, plec.prova), puntuacions_desades(model, plec.nom))
    esperada = epoca_desada(model, plec.nom)
    if dif > TOLERANCIA or r["epoca"] != esperada:
        raise SystemExit(
            f"{model} {plec.nom}: el model reconstruït no és l'avaluat (època {r['epoca']} contra "
            f"{esperada}, diferència màxima {dif:.2e}). No es desa res."
        )
    import torch

    ruta = ruta_model(model, plec.nom)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conf = asdict(ent.conf)
    conf["veins"] = list(conf["veins"])
    torch.save({"estat": r["model"].state_dict(), "configuracio": conf, "epoca": r["epoca"]}, ruta)
    return {"epoca": r["epoca"], "diferencia": dif, "segons": r["segons"]}


def carrega(model: str, rec: dict, plec, comprova: bool = True):
    """Model desat i el seu entorn; comprova la paritat amb les puntuacions de prova desades."""
    import torch

    ruta = ruta_model(model, plec.nom)
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: executa abans «bloc9 reconstrueix».")
    ent = entorn(model, rec, plec)
    desat = torch.load(ruta, map_location=rec["disp"])
    if desat["configuracio"]["ocult"] != ent.conf.ocult:
        raise SystemExit(f"{ruta}: la configuració no és la de la llavor 0.")
    xarxa = ent.arq.fabrica(ent.dades, ent.conf, 0, rec["disp"])
    xarxa.load_state_dict(desat["estat"])
    xarxa.eval()
    if comprova:
        dif = diferencia(logits(xarxa, ent, plec.prova), puntuacions_desades(model, plec.nom))
        if dif > TOLERANCIA:
            raise SystemExit(f"{ruta}: la puntuació no coincideix amb la desada ({dif:.2e}).")
    return xarxa, ent


def reconstrueix(arguments: list[str]) -> int:
    """Tasca «bloc9 reconstrueix»."""
    lector = argparse.ArgumentParser(prog="bloc9 reconstrueix")
    lector.add_argument("--models", nargs="+", default=list(MODELS_GNN), choices=list(MODELS_GNN))
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    lector.add_argument("--forca", action="store_true")
    opcions = lector.parse_args(arguments)
    from tfm_aml.models import e5, gnn
    from tfm_aml.models.paritat import context_prova

    disp = e5.dispositiu(opcions.dispositiu)
    gnn.prepara_determinisme()
    ctx, plecs, _ = context_prova()
    rec = recursos(ctx, disp, opcions.models)
    for model in opcions.models:
        for plec in plecs:
            if ruta_model(model, plec.nom).exists() and not opcions.forca:
                registre.info(f"{model} {plec.nom}: ja reconstruït")
                continue
            registre.info(f"{model} {plec.nom}: entrenament amb la configuració de la llavor 0")
            inici = time.perf_counter()
            r = reconstrueix_plec(model, rec, ctx, plec)
            registre.info(
                f"[OK] {model} {plec.nom}: època {r['epoca']}, diferència màxima de puntuació "
                f"{r['diferencia']:.1e}, {time.perf_counter() - inici:.0f} s"
            )
    return 0
