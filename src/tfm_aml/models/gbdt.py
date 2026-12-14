"""Bloc 5b: E2, E3 i E4, XGBoost ajustat amb Optuna per plec (D11).

Escala d'ablació: E2 = grup 1 (les 10 variables de l'E1; només canvia el model), E3 = grups 1 i 2
(finestres d'1 h, 6 h i 24 h), E4 = grups 1, 2 i 3 (graf). Els tres models comparteixen el mateix
espai de cerca, el mateix nombre de proves i la mateixa llavor del mostrejador, de manera que una
diferència entre dos esglaons no pot venir d'una cerca més afortunada (Akiba et al., 2019).

Per a cada plec es fa un estudi propi: l'objectiu és l'AP de la validació d'aquell plec (mai la
d'un altre, perquè la validació de F2 i F3 és el període de prova de F1 i F2; Tashman, 2000;
Cerqueira et al., 2020). Cada prova entrena amb parada anticipada de 50 rondes sobre l'AUC-PR de
la validació (D4) i un màxim de 1000 arbres. La primera prova de cada estudi és la configuració
de xgb_mini, de manera que el model ajustat no pot ser pitjor que la referència a la validació.
El model final és el de la millor prova, sense tornar-lo a ajustar. scale_pos_weight és
negatius/positius de l'entrenament del plec, com a xgb_mini.

L'espai, el nombre de proves i els paràmetres fixos són a ESPECIFICACIO; la seva signatura SHA-256
és a D11 i l'executor es nega a funcionar si el codi no coincideix amb el registre. El dispositiu
(GPU per defecte, D0) no forma part de l'especificació: amb «--dispositiu cpu» l'estudi reprodueix
exactament el del projecte antic.
"""

import hashlib
import json
import time
from typing import Optional

import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import average_precision_score

from tfm_aml.variables import comportament, graf
from tfm_aml.variables.transaccionals import GRUP1

DECISIO = "D11"
FINESTRES = ("1h", "6h", "24h")
MODELS = ("e2", "e3", "e4")
GRUPS = {"e2": ("grup1",), "e3": ("grup1", "grup2"), "e4": ("grup1", "grup2", "grup3")}

ESPECIFICACIO = {
    "versio": 1,
    "models": {m: list(g) for m, g in GRUPS.items()},
    "objectiu": "average_precision_score a la validació del propi plec",
    "proves": 40,
    "maxim_arbres": 1000,
    "rondes_parada": 50,
    "scale_pos_weight": "negatius/positius de l'entrenament del plec",
    "fixos": {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "eval_metric": "aucpr",
        "max_bin": 256,
    },
    "espai": {
        "max_depth": {"tipus": "int", "minim": 3, "maxim": 8},
        "learning_rate": {"tipus": "float", "minim": 0.03, "maxim": 0.3, "log": True},
        "min_child_weight": {"tipus": "float", "minim": 1.0, "maxim": 100.0, "log": True},
        "subsample": {"tipus": "float", "minim": 0.5, "maxim": 1.0},
        "colsample_bytree": {"tipus": "float", "minim": 0.4, "maxim": 1.0},
        "reg_lambda": {"tipus": "float", "minim": 0.1, "maxim": 100.0, "log": True},
        "reg_alpha": {"tipus": "float", "minim": 0.001, "maxim": 10.0, "log": True},
    },
    "partida": {
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.001,
    },
    "mostrejador": {"nom": "TPE", "llavor": 42, "proves_inicials": 10},
    "podador": {
        "nom": "mediana",
        "proves_inicials": 10,
        "passos_escalfament": 50,
        "interval_passos": 10,
        "informa_cada": 10,
    },
}


# Variables


def columnes_grups() -> dict[str, list[str]]:
    return {
        "grup1": list(GRUP1),
        "grup2": comportament.noms_variables(FINESTRES),
        "grup3": graf.noms_variables(graf.HORES_GRAF),
    }


def columnes(model: str) -> list[str]:
    """Columnes de la matriu del Bloc 4a que veu el model, en l'ordre de la matriu."""
    if model not in GRUPS:
        raise ValueError(f"Model desconegut: {model} (admesos: {', '.join(MODELS)})")
    grups = columnes_grups()
    return [c for nom in GRUPS[model] for c in grups[nom]]


# Espai de cerca


def suggereix(prova, espai: Optional[dict] = None) -> dict:
    espai = ESPECIFICACIO["espai"] if espai is None else espai
    sortida = {}
    for nom, d in espai.items():
        if d["tipus"] == "int":
            sortida[nom] = prova.suggest_int(nom, int(d["minim"]), int(d["maxim"]))
        else:
            sortida[nom] = prova.suggest_float(
                nom, float(d["minim"]), float(d["maxim"]), log=bool(d.get("log", False))
            )
    return sortida


def dins_espai(parametres: dict, espai: Optional[dict] = None) -> bool:
    espai = ESPECIFICACIO["espai"] if espai is None else espai
    return set(parametres) == set(espai) and all(
        espai[k]["minim"] <= parametres[k] <= espai[k]["maxim"] for k in espai
    )


def rao_classes(y) -> float:
    y = np.asarray(y)
    return float((y == 0).sum() / max(int((y == 1).sum()), 1))


def parametres_xgb(
    parametres: dict,
    y_entrenament,
    llavor: int,
    dispositiu: str = "cuda",
    scale_pos_weight: Optional[float] = None,
) -> dict:
    """scale_pos_weight None és el de D11 (negatius/positius de l'entrenament)."""
    pes = rao_classes(y_entrenament) if scale_pos_weight is None else float(scale_pos_weight)
    p = {**ESPECIFICACIO["fixos"], "scale_pos_weight": pes, "seed": int(llavor), **parametres}
    p["max_depth"] = int(p["max_depth"])
    if dispositiu != "cpu":
        p["device"] = dispositiu
    return p


def podador():
    c = ESPECIFICACIO["podador"]
    return optuna.pruners.MedianPruner(
        n_startup_trials=int(c["proves_inicials"]),
        n_warmup_steps=int(c["passos_escalfament"]),
        interval_steps=int(c["interval_passos"]),
    )


class Poda(xgb.callback.TrainingCallback):
    """Informa Optuna de l'AUC-PR de validació cada «cada» rondes i atura la prova si cal."""

    def __init__(self, prova, cada: Optional[int] = None):
        self.prova = prova
        self.cada = int(ESPECIFICACIO["podador"]["informa_cada"] if cada is None else cada)

    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % self.cada == 0:
            self.prova.report(float(evals_log["validacio"]["aucpr"][-1]), step=epoch + 1)
            if self.prova.should_prune():
                raise optuna.TrialPruned()
        return False


# Ajust


def matrius(x_e, y_e, x_v, y_v):
    """(entrenament, validació per a la parada anticipada, validació per puntuar). Es construeixen
    una sola vegada per estudi: la discretització de les dades és la part cara de cada prova."""
    d_e = xgb.QuantileDMatrix(
        x_e, label=np.asarray(y_e), max_bin=int(ESPECIFICACIO["fixos"]["max_bin"])
    )
    d_v = xgb.QuantileDMatrix(x_v, label=np.asarray(y_v), ref=d_e)
    return d_e, d_v, xgb.DMatrix(x_v)


def entrena(d_e, d_v, parametres, maxim_arbres=None, callbacks=(), rondes_parada=None):
    maxim_arbres = ESPECIFICACIO["maxim_arbres"] if maxim_arbres is None else maxim_arbres
    paciencia = ESPECIFICACIO["rondes_parada"] if rondes_parada is None else rondes_parada
    model = xgb.train(
        parametres,
        d_e,
        num_boost_round=int(maxim_arbres),
        evals=[(d_v, "validacio")],
        early_stopping_rounds=int(paciencia),
        verbose_eval=False,
        callbacks=list(callbacks),
    )
    return model, int(model.best_iteration) + 1


def puntua(model, x, arbres: int) -> np.ndarray:
    matriu = x if isinstance(x, xgb.DMatrix) else xgb.DMatrix(x)
    return model.predict(matriu, iteration_range=(0, int(arbres)))


def a_bytes(model) -> bytes:
    return bytes(model.save_raw("ubj"))


def de_bytes(dades):
    model = xgb.Booster()
    model.load_model(bytearray(dades))
    return model


def comprova_etiquetes(y_e, y_v) -> None:
    for nom, y in (("entrenament", y_e), ("validació", y_v)):
        y = np.asarray(y)
        if y.min() == y.max():
            raise ValueError(f"L'{nom} ha de tenir positius i negatius.")


def ajusta(
    x_e,
    y_e,
    x_v,
    y_v,
    proves=None,
    llavor=0,
    dispositiu="cuda",
    avis=None,
    espai=None,
    rondes_parada=None,
    scale_pos_weight=None,
) -> dict:
    """Un estudi d'Optuna amb l'entrenament i la validació d'un plec. No rep cap fila de prova."""
    proves = int(ESPECIFICACIO["proves"] if proves is None else proves)
    comprova_etiquetes(y_e, y_v)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    inici = time.perf_counter()
    d_e, d_v, d_v_puntua = matrius(x_e, y_e, x_v, y_v)
    y_v = np.asarray(y_v)
    m = ESPECIFICACIO["mostrejador"]
    estudi = optuna.create_study(
        direction="maximize",
        pruner=podador(),
        sampler=optuna.samplers.TPESampler(
            seed=int(m["llavor"]), n_startup_trials=int(m["proves_inicials"])
        ),
    )
    estudi.enqueue_trial(dict(ESPECIFICACIO["partida"]))
    millor = {"ap": -1.0}

    def objectiu(prova):
        parametres = suggereix(prova, espai)
        t = time.perf_counter()
        model, arbres = entrena(
            d_e,
            d_v,
            parametres_xgb(parametres, y_e, llavor, dispositiu, scale_pos_weight),
            callbacks=[Poda(prova)],
            rondes_parada=rondes_parada,
        )
        segons = time.perf_counter() - t
        s_v = puntua(model, d_v_puntua, arbres)
        ap = float(average_precision_score(y_v, s_v))
        prova.set_user_attr("arbres", arbres)
        prova.set_user_attr("segons", segons)
        if ap > millor["ap"]:
            millor.update(
                ap=ap,
                parametres=dict(parametres),
                arbres=arbres,
                dades=a_bytes(model),
                s_validacio=s_v,
                segons=segons,
                numero=prova.number,
            )
        return ap

    def informa(_estudi, prova):
        if avis is None:
            return
        if prova.state == optuna.trial.TrialState.COMPLETE:
            avis(
                f"    prova {prova.number}: AP de validació {prova.value:.4f}, "
                f"{prova.user_attrs['arbres']} arbres, {prova.user_attrs['segons']:.0f} s"
            )
        else:
            avis(f"    prova {prova.number}: podada")

    estudi.optimize(objectiu, n_trials=proves, callbacks=[informa], gc_after_trial=True)
    if "dades" not in millor:
        raise RuntimeError("Cap prova no s'ha completat.")
    estats = optuna.trial.TrialState
    # Una prova podada té com a valor l'últim AUC-PR intermedi, que no és l'AP de validació.
    files = [
        {
            "prova": t.number,
            "estat": t.state.name,
            "ap_validacio": float(t.value) if t.state == estats.COMPLETE else float("nan"),
            "darrer_aucpr": (
                float(t.value) if t.state == estats.PRUNED and t.value is not None else float("nan")
            ),
            "arbres": int(t.user_attrs.get("arbres", 0)),
            "segons": float(t.user_attrs.get("segons", float("nan"))),
            **dict(t.params.items()),
        }
        for t in estudi.trials
    ]
    primera = estudi.trials[0]
    return {
        "model": de_bytes(millor["dades"]),
        "dades": millor["dades"],
        "parametres": millor["parametres"],
        "arbres": millor["arbres"],
        "ap_validacio": millor["ap"],
        "s_validacio": millor["s_validacio"],
        "millor_prova": millor["numero"],
        "segons_millor": millor["segons"],
        "proves": len(estudi.trials),
        "completades": sum(t.state == estats.COMPLETE for t in estudi.trials),
        "podades": sum(t.state == estats.PRUNED for t in estudi.trials),
        "ap_partida": float(primera.value) if primera.state == estats.COMPLETE else float("nan"),
        "segons": time.perf_counter() - inici,
        "files_proves": files,
    }


def reajusta(
    x_e,
    y_e,
    x_v,
    y_v,
    parametres,
    llavor,
    dispositiu="cuda",
    rondes_parada=None,
    scale_pos_weight=None,
) -> dict:
    """Mateixos hiperparàmetres i una altra llavor, amb parada anticipada a la validació del plec.
    Per a les llavors 1 a N-1 (la 0 és la de l'estudi)."""
    comprova_etiquetes(y_e, y_v)
    inici = time.perf_counter()
    d_e, d_v, d_v_puntua = matrius(x_e, y_e, x_v, y_v)
    model, arbres = entrena(
        d_e,
        d_v,
        parametres_xgb(parametres, y_e, llavor, dispositiu, scale_pos_weight),
        rondes_parada=rondes_parada,
    )
    s_v = puntua(model, d_v_puntua, arbres)
    segons = time.perf_counter() - inici
    return {
        "model": model,
        "dades": a_bytes(model),
        "parametres": dict(parametres),
        "arbres": arbres,
        "s_validacio": s_v,
        "ap_validacio": float(average_precision_score(np.asarray(y_v), s_v)),
        "segons": segons,
        "segons_millor": segons,
        "proves": 0,
        "completades": 0,
        "podades": 0,
        "millor_prova": -1,
        "ap_partida": float("nan"),
        "files_proves": [],
    }


# Signatura


def signatura(especificacio: Optional[dict] = None) -> str:
    cos = ESPECIFICACIO if especificacio is None else especificacio
    text = json.dumps(cos, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("ascii")).hexdigest()
