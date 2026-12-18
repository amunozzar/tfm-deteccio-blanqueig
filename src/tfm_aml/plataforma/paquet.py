"""Bloc 10a (D26): paquet de models de la plataforma.

  bloc10 paquet   desa e4_s6, l'E6 i comb_s6_e6 del plec F3 (llavor 0) a data/processed/plataforma

Cada component es reconstrueix i es comprova contra les puntuacions de prova desades abans de
desar res: e4_s6 amb explicabilitat.reconstrueix (Bloc 5e) i l'E6 amb els pesos del Bloc 9
(reconstruccio_gnn.carrega). La combinació desa la mitjana i la desviació del logit de validació
de cada component (D23), el seu llindar k240 i un calibrador isotònic ajustat a la validació amb el
mètode de D14. El manifest guarda l'empremta SHA-256 de cada fitxer; la plataforma no arrenca si
algun no hi coincideix.
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime

import numpy as np

from tfm_aml import missatges
from tfm_aml.plataforma.especificacio import LLAVOR, PLEC, RUTA_PAQUET, SERVIT, signatura_d26

registre = missatges.obte(__name__)

DECISIO = "D26"
FITXERS = {
    "e4_s6": "e4_s6.ubj",
    "calibrador_e4_s6": "calibrador_e4_s6.json",
    "e6": "e6.pt",
    "atributs_e6": "atributs_e6.json",
    "calibrador_comb_s6_e6": "calibrador_comb_s6_e6.json",
}


def empremta(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for tros in iter(lambda: f.read(1 << 20), b""):
            h.update(tros)
    return h.hexdigest()


def plec_f3(plecs):
    plec = next((p for p in plecs if p.nom == PLEC), None)
    if plec is None:
        raise SystemExit(f"El protocol no té el plec {PLEC}.")
    return plec


def info_protocol(model: str) -> dict:
    from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL

    ruta = RUTA_INFORMES_PROTOCOL / ETIQUETA / model / f"{PLEC}_s{LLAVOR}.json"
    return json.loads(ruta.read_text(encoding="utf-8"))


def puntuacions_desades(model: str) -> dict:
    from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
    from tfm_aml.avaluacio.protocol import ETIQUETA

    return dict(np.load(RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / model / f"{PLEC}_s{LLAVOR}.npz"))


def paquet_e4(ctx, plec, dispositiu: str) -> dict:
    from tfm_aml.avaluacio.protocol import ETIQUETA
    from tfm_aml.models import gbdt
    from tfm_aml.models.calibratge import RUTA_CALIBRATGE
    from tfm_aml.models.escala import carrega_matriu
    from tfm_aml.models.explicabilitat import font_nova, reconstrueix

    columnes = gbdt.columnes("e4")
    x = carrega_matriu(columnes, ctx)
    font = font_nova()
    booster, arbres, dif, _ = reconstrueix(
        font.info("e4_s6", PLEC), font.prova("e4_s6", PLEC), x, ctx.y, plec, dispositiu
    )
    (RUTA_PAQUET / FITXERS["e4_s6"]).write_bytes(gbdt.a_bytes(booster))
    calibrador = RUTA_CALIBRATGE / ETIQUETA / "e4_s6" / f"{PLEC}_s{LLAVOR}.json"
    if not calibrador.exists():
        raise SystemExit(f"Falta {calibrador}: executa abans el calibratge de D14.")
    shutil.copyfile(calibrador, RUTA_PAQUET / FITXERS["calibrador_e4_s6"])
    registre.info(f"e4_s6 {PLEC}: {arbres} arbres, diferència amb les desades {dif:.1e}")
    return {"columnes": columnes, "arbres": int(arbres), "diferencia": float(dif)}


def paquet_e6(ctx, plec, dispositiu: str) -> dict:
    from tfm_aml.models.reconstruccio_gnn import carrega, recursos, ruta_model
    from tfm_aml.plataforma.gnn_flux import ajusta_atributs, aplica_atributs

    rec = recursos(ctx, dispositiu, ["e6"])
    _, ent = carrega("e6", rec, plec)
    shutil.copyfile(ruta_model("e6", PLEC), RUTA_PAQUET / FITXERS["e6"])
    atributs = ajusta_atributs(rec["x"], rec["noms"], plec.entrenament)
    files = plec.prova
    desats = aplica_atributs(rec["x"][files], rec["noms"], atributs)
    if not np.array_equal(desats, ent.xa[files].cpu().numpy()):
        raise SystemExit("Els atributs amb els estadístics desats no són els de l'E6.")
    (RUTA_PAQUET / FITXERS["atributs_e6"]).write_text(json.dumps(atributs), encoding="utf-8")
    registre.info(f"e6 {PLEC}: pesos del Bloc 9 amb paritat comprovada")
    return {"grup1": rec["noms"], "configuracio": json_conf(ent.conf)}


def json_conf(conf) -> dict:
    from dataclasses import asdict

    c = asdict(conf)
    c["veins"] = list(c["veins"])
    return c


def logit_validacio(model: str) -> dict:
    from tfm_aml.models.explicacions import logit_probabilitat

    lv = logit_probabilitat(puntuacions_desades(model)["validacio"])
    return {"mitjana": float(lv.mean()), "desviacio": float(max(lv.std(), 1e-12))}


def paquet_comb(ctx, plec) -> dict:
    from tfm_aml.models.calibratge import ajusta_isotonica, desa

    z = puntuacions_desades(SERVIT)
    calibrador = ajusta_isotonica(z["validacio"], ctx.y[plec.validacio])
    desa(calibrador, RUTA_PAQUET / FITXERS["calibrador_comb_s6_e6"])
    return {"components": ["e4_s6", "e6"], **{m: logit_validacio(m) for m in ("e4_s6", "e6")}}


def manifest(ctx, plec, pi_ref, parts: dict) -> dict:
    from tfm_aml.avaluacio.metriques import Puntuacions, llindars_de_json

    m = {
        "decisio": DECISIO,
        "signatura_d26": signatura_d26(),
        "plec": PLEC,
        "llavor": LLAVOR,
        "servit": SERVIT,
        "inici_dades": ctx.inici.isoformat(),
        "pi_ref": float(pi_ref),
        "llindars_k240": {
            m: float(llindars_de_json(info_protocol(m)["llindars"])["k240"])
            for m in ("e4_s6", "e6", SERVIT)
        },
        "prova": {
            m: Puntuacions(
                np.asarray(puntuacions_desades(m)["prova"], np.float64), ctx.y[plec.prova]
            ).estadistics(pi_ref=pi_ref)["ap_std"]
            for m in ("e4_s6", "e6", SERVIT)
        },
        **parts,
        "creat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    m["empremtes"] = {clau: empremta(RUTA_PAQUET / nom) for clau, nom in FITXERS.items()}
    return m


def carrega_manifest() -> dict:
    """Manifest del paquet, amb les empremtes comprovades."""
    ruta = RUTA_PAQUET / "manifest.json"
    if not ruta.exists():
        raise SystemExit("No hi ha paquet de la plataforma: executa abans «bloc10 paquet».")
    m = json.loads(ruta.read_text(encoding="utf-8"))
    for clau, nom in FITXERS.items():
        if empremta(RUTA_PAQUET / nom) != m["empremtes"][clau]:
            raise SystemExit(f"{nom} no coincideix amb el manifest: el paquet s'ha modificat.")
    if m["signatura_d26"] != signatura_d26():
        raise SystemExit("El paquet es va fer amb una altra especificació de D26.")
    return m


def paquet(arguments: list[str]) -> int:
    """Tasca «bloc10 paquet»."""
    lector = argparse.ArgumentParser(prog="bloc10 paquet")
    lector.add_argument("--dispositiu", default="cuda", choices=["cuda", "cpu"])
    opcions = lector.parse_args(arguments)
    from tfm_aml.models import e5, gnn
    from tfm_aml.models.escala import assegura_especificacio
    from tfm_aml.models.paritat import context_prova

    assegura_especificacio(DECISIO, signatura_d26())
    gnn.prepara_determinisme()
    ctx, plecs, pi_ref = context_prova()
    plec = plec_f3(plecs)
    RUTA_PAQUET.mkdir(parents=True, exist_ok=True)
    parts = {
        "e4_s6": paquet_e4(ctx, plec, opcions.dispositiu),
        "e6": paquet_e6(ctx, plec, e5.dispositiu(opcions.dispositiu)),
        SERVIT: paquet_comb(ctx, plec),
    }
    m = manifest(ctx, plec, pi_ref, parts)
    (RUTA_PAQUET / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    registre.info(
        f"Paquet desat a {RUTA_PAQUET}: llindars k240 "
        + ", ".join(f"{k} {v:.4f}" for k, v in m["llindars_k240"].items())
    )
    return 0
