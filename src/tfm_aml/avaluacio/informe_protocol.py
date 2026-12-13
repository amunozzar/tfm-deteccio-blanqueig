"""Bloc 3c: informe del protocol (mitjanes entre plecs, intervals per bootstrap i diferències).

Els intervals condicionen als models entrenats i als llindars fixats a la validació: recullen el
soroll de la mostra de prova, però no el de la validació ni el de l'entrenament. Per això són una
fita inferior de la incertesa. Una diferència entre models es considera real si l'interval
aparellat no conté 0 i supera la diferència entre llavors del model de referència (regla
placebo; Bouthillier et al., 2021).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from tfm_aml import missatges
from tfm_aml.avaluacio.bootstrap import (
    clusters_plecs,
    diferencia_aparellada,
    executa_bootstrap,
    interval,
    soroll_llavors,
    taula_punts,
)
from tfm_aml.avaluacio.context import construeix_context
from tfm_aml.avaluacio.execucio import RUTA_PUNTUACIONS_PROTOCOL
from tfm_aml.avaluacio.metriques import (
    ALERTES_REFERENCIA,
    PRESSUPOSTOS,
    RAONS_COST,
    Puntuacions,
    llindars_de_json,
    n_alertes,
)
from tfm_aml.avaluacio.ordenacio import Ordenacio
from tfm_aml.avaluacio.plecs import fes_plecs
from tfm_aml.avaluacio.protocol import ETIQUETA, RUTA_INFORMES_PROTOCOL, protocol_congelat
from tfm_aml.memoria.estil import (
    PALETA,
    TEXT_SECUNDARI,
    aplica_estil,
    desa_figura,
    eix_decimal,
    llegenda_dreta,
    plt,
)

registre = missatges.obte(__name__)

MODELS_PER_DEFECTE = ["xgb_mini:0", "xgb_mini:1", "xgb_mini:2", "ach:0", "random:0"]
METRIQUES_DIFERENCIA = (
    "ap_std",
    "precisio240",
    "recall240",
    "recall_normalitzat240",
    "cost_relatiu_r10",
    "cost_relatiu_r100",
    "cost_capacitat_r100",
)


class Informe:
    """Acumula les línies de l'informe, les escriu a la consola i les desa en un fitxer."""

    def __init__(self):
        self.linies: list[str] = []

    def __call__(self, text: str = "") -> None:
        self.linies.append(text)
        registre.info(text)

    def desa(self, ruta: Path) -> None:
        ruta.write_text("\n".join(self.linies) + "\n", encoding="utf-8")


def carrega_model(especificacio: str, plecs, ctx, particions) -> dict:
    nom, llavor = especificacio.split(":")
    puntuacions = RUTA_PUNTUACIONS_PROTOCOL / ETIQUETA / nom
    informes = RUTA_INFORMES_PROTOCOL / ETIQUETA / nom
    resultat = {"puntuacions": [], "llindars": [], "info": [], "prova": [], "tram": None}
    for i, plec in enumerate(plecs):
        fitxer = puntuacions / f"{plec.nom}_s{llavor}.npz"
        if not fitxer.exists():
            raise SystemExit(f"Falta {fitxer}: executa «bloc3 executa-protocol --model {nom}».")
        z = np.load(fitxer)
        if len(z["prova"]) != len(plec.prova) or len(z["validacio"]) != len(plec.validacio):
            raise SystemExit(
                f"{fitxer.name}: la mida no és la del protocol (ha canviat el protocol?)"
            )
        resultat["puntuacions"].append(
            Puntuacions(
                z["prova"],
                ctx.y[plec.prova],
                ctx.amb_intent[plec.prova],
                ctx.tipologia[plec.prova],
                particions[i],
                ctx.noms_tipologies,
            )
        )
        resultat["prova"].append(z["prova"])
        info = json.loads((informes / f"{plec.nom}_s{llavor}.json").read_text(encoding="utf-8"))
        resultat["llindars"].append(llindars_de_json(info["llindars"]))
        resultat["info"].append(info)
        if "tram" in z.files:
            resultat["tram"] = z["tram"]
    return resultat


def corba_pr(puntuacions: Puntuacions) -> tuple[np.ndarray, np.ndarray]:
    encerts = np.cumsum(puntuacions.y)[puntuacions.finals]
    alertes = puntuacions.finals + 1.0
    return encerts / encerts[-1], encerts / alertes


class Taula:
    """Estimacions puntuals i intervals de tots els models, amb una funció per formatar cel·les."""

    def __init__(self, claus, punts, intervals, columnes):
        self.index = {k: i for i, k in enumerate(claus)}
        self.claus, self.punts, self.intervals, self.columnes = claus, punts, intervals, columnes
        self.agregat = len(columnes) - 1

    def valor(self, nom, fila, clau) -> float:
        return float(self.punts[nom][fila, self.index[clau]])

    def cella(self, nom, fila, clau, decimals=4) -> str:
        i = self.index[clau]
        punt = self.punts[nom][fila, i]
        baix, alt = self.intervals[nom][0][fila, i], self.intervals[nom][1][fila, i]
        return f"{punt:.{decimals}f} [{baix:.{decimals}f}, {alt:.{decimals}f}]"


def seccio_principal(informe, t: Taula, noms, ctx, plecs, models, pi_ref_ach) -> None:
    informe("")
    informe(
        "B. Mètriques principals (mitjana entre plecs i interval del 95 %; per plec, l'estimació)"
    )
    etiquetes = (
        ("ap_std", "AP estandarditzada"),
        ("ap", "AP crua"),
        ("lift", "lift de l'AP"),
        ("precisio240", "precisió a 240 al dia"),
        ("recall240", "recall a 240 al dia"),
        ("recall_normalitzat240", "recall normalitzat a 240 al dia"),
        ("lift240", "lift a 240 al dia"),
    )
    for nom in noms:
        informe(f"  {nom}")
        for clau, text in etiquetes:
            per_plec = " ".join(
                f"{t.columnes[f]}={t.valor(nom, f, clau):.4f}" for f in range(len(plecs))
            )
            informe(f"    {text}: {t.cella(nom, t.agregat, clau)} ({per_plec})")
        ap_ach = [
            Ordenacio(
                models[nom]["prova"][f][ctx.ach[plec.prova]].astype(float),
                ctx.y[plec.prova][ctx.ach[plec.prova]],
            ).ap(pi_ref_ach)
            for f, plec in enumerate(plecs)
        ]
        detall = " ".join(f"{a:.4f}" for a in ap_ach)
        informe(
            f"    AP estandarditzada només amb l'ACH (sense interval): {np.mean(ap_ach):.4f} "
            f"({detall})"
        )


def seccions_operatives(informe, t: Taula, noms, noms_tipologies) -> None:
    informe("")
    informe("C. Sensibilitat al pressupost d'alertes (precisió, recall i recall normalitzat)")
    for nom in noms:
        informe(f"  {nom}")
        for b in PRESSUPOSTOS:
            informe(
                f"    {b} al dia (k = {t.valor(nom, t.agregat, f'k{b}'):.0f}): precisió "
                f"{t.cella(nom, t.agregat, f'precisio{b}')}, recall "
                f"{t.cella(nom, t.agregat, f'recall{b}')}, "
                f"recall normalitzat {t.cella(nom, t.agregat, f'recall_normalitzat{b}')}"
            )
    informe("")
    informe(
        "D. Cost esperat (fals positiu 1, fals negatiu igual a la raó; cost relatiu < 1 és millor "
        "que no alertar)"
    )
    for nom in noms:
        informe(f"  {nom}")
        for r in RAONS_COST:
            informe(
                f"    raó {r}: llindar de validació, cost relatiu "
                f"{t.cella(nom, t.agregat, f'cost_relatiu_r{r}', 3)}, "
                f"alertes al dia {t.cella(nom, t.agregat, f'alertes_dia_r{r}', 0)}, "
                f"recall {t.cella(nom, t.agregat, f'recall_r{r}', 3)}; capacitat de 240 al dia, "
                f"cost relatiu {t.cella(nom, t.agregat, f'cost_capacitat_r{r}', 3)}"
            )
    informe("")
    informe(
        "E. Recall per tipologia (micro, ponderat pels positius; la tipologia només serveix per "
        "avaluar)"
    )
    for nom in noms:
        informe(f"  {nom}")
        for b in (240, 1000):
            informe(
                f"    {b} al dia: amb intent "
                f"{t.cella(nom, t.agregat, f'recall{b}_amb_intent', 3)}, "
                f"sense intent {t.cella(nom, t.agregat, f'recall{b}_sense_intent', 3)}"
            )
            for tip in noms_tipologies:
                informe(
                    f"       {tip}: {t.valor(nom, t.agregat, f'positius_tipologia_{tip}'):.0f} "
                    "positius, "
                    f"recall {t.cella(nom, t.agregat, f'recall{b}_tipologia_{tip}', 3)}"
                )
    informe("")
    informe(
        "F. Llindar de validació de 240 alertes al dia aplicat sense canvis a la prova (deriva "
        "del volum)"
    )
    for nom in noms:
        per_plec = " ".join(
            f"{t.columnes[f]}={t.valor(nom, f, 'llindar_capacitat_alertes_dia'):.0f}"
            for f in range(t.agregat)
        )
        informe(
            f"  {nom}: alertes al dia "
            f"{t.cella(nom, t.agregat, 'llindar_capacitat_alertes_dia', 0)} "
            f"({per_plec}), precisió {t.cella(nom, t.agregat, 'llindar_capacitat_precisio', 3)}, "
            f"recall {t.cella(nom, t.agregat, 'llindar_capacitat_recall', 3)}"
        )


def veredicte(zero_dins: bool, supera_soroll: bool, placebo: bool) -> str:
    text = (
        "no es distingeix"
        if zero_dins
        else ("real" if supera_soroll else "dins del soroll entre llavors")
    )
    return f"placebo: {text}" if placebo else text


def seccio_diferencies(informe, t: Taula, noms, referencia, extraccions, nivell) -> list[dict]:
    familia = referencia.split(":")[0]
    bessons = [n for n in noms if n.split(":")[0] == familia]
    soroll = soroll_llavors([t.punts[n][t.agregat] for n in bessons])
    informe("")
    informe(
        f"G. Diferències aparellades respecte de {referencia} (model menys referència; interval "
        f"del {int(nivell * 100)} %)"
    )
    if soroll is None:
        informe("  (cal una segona llavor del model de referència per a la regla placebo)")
    files = []
    for nom in noms:
        if nom == referencia:
            continue
        informe(f"  {nom} menys {referencia}")
        d, baix, alt, fraccio = diferencia_aparellada(
            extraccions[nom], extraccions[referencia], t.punts[nom], t.punts[referencia], nivell
        )
        for clau in METRIQUES_DIFERENCIA:
            i = t.index[clau]
            zero_dins = baix[t.agregat, i] <= 0.0 <= alt[t.agregat, i]
            supera = soroll is None or abs(d[t.agregat, i]) > soroll[i]
            text_soroll = "" if soroll is None else f", soroll entre llavors {soroll[i]:.4f}"
            informe(
                f"    {clau}: {d[t.agregat, i]:+.4f} [{baix[t.agregat, i]:+.4f}, "
                f"{alt[t.agregat, i]:+.4f}], "
                f"P(model > referència) = {fraccio[t.agregat, i]:.2f}{text_soroll}; "
                f"{veredicte(zero_dins, supera, nom in bessons)}"
            )
        for f in range(t.agregat + 1):
            for clau in t.claus:
                i = t.index[clau]
                files.append(
                    {
                        "model": nom,
                        "referencia": referencia,
                        "plec": t.columnes[f],
                        "metrica": clau,
                        "diferencia": float(d[f, i]),
                        "inferior": float(baix[f, i]),
                        "superior": float(alt[f, i]),
                        "fraccio_positiva": float(fraccio[f, i]),
                    }
                )
    return files


def seccio_eficiencia(informe, t: Taula, noms, models) -> None:
    informe("")
    informe("H. Eficiència")
    for nom in noms:
        info = models[nom]["info"]
        entrenament = sum(x["segons_entrenament"] for x in info)
        puntuacio = sum(x["segons_puntuacio"] for x in info)
        files = sum(x["n_prova"] for x in info)
        kg = np.nansum([x["kg_co2"] for x in info])
        arbres = ",".join(str(x["n_arbres"]) for x in info)
        velocitat = files / puntuacio if puntuacio > 0 else float("nan")
        mida = max(x["bytes_model"] for x in info) / 1e6
        informe(
            f"  {nom}: entrenament {entrenament:.1f} s, puntuació {velocitat:.0f} files per segon, "
            f"arbres [{arbres}], mida {mida:.2f} MB, kg de CO2 {kg:.2e}, "
            f"recall normalitzat a 240 {t.cella(nom, t.agregat, 'recall_normalitzat240')}"
        )


def seccio_tram(informe, noms, models, ctx, plecs) -> None:
    informe("")
    informe(
        "I. Tram final (política d'informar de tots dos): AP de l'últim plec amb el tram i sense"
    )
    ultim = plecs[-1]
    tram = np.flatnonzero(ctx.hores >= ctx.hora_tall)
    for nom in noms:
        if models[nom]["tram"] is None:
            continue
        s_nucli = models[nom]["prova"][-1].astype(float)
        y_nucli = ctx.y[ultim.prova]
        s_tot = np.r_[s_nucli, models[nom]["tram"].astype(float)]
        y_tot = np.r_[y_nucli, ctx.y[tram]]
        informe(
            f"  {nom}: AP del nucli {Ordenacio(s_nucli, y_nucli).ap():.4f}, AP amb el tram final "
            f"{Ordenacio(s_tot, y_tot).ap():.4f} (tram: {len(tram)} files, "
            f"{int(ctx.y[tram].sum())} positius)"
        )


def figura(t: Taula, noms, referencia, models, pi_ref, plecs, sufix) -> None:
    aplica_estil()
    fig, (esquerra, dreta) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    for f in range(len(plecs)):
        recall, precisio = corba_pr(models[referencia]["puntuacions"][f])
        esquerra.plot(recall, precisio, color=PALETA[f], lw=1.2, label=f"Plec {t.columnes[f]}")
    esquerra.axhline(pi_ref, color=TEXT_SECUNDARI, ls=":", lw=1.0, label="Prevalença")
    esquerra.set_yscale("log")
    eix_decimal(esquerra.yaxis)
    esquerra.set_xlabel("Recall")
    esquerra.set_ylabel("Precisió (escala logarítmica)")
    esquerra.set_title(f"Corba PR de {referencia} per plec")
    llegenda_dreta(esquerra)
    x = np.arange(len(PRESSUPOSTOS))
    amplada = 0.8 / len(noms)
    for j, nom in enumerate(noms):
        claus = [f"recall{b}" for b in PRESSUPOSTOS]
        v = np.array([t.valor(nom, t.agregat, c) for c in claus])
        baix = np.array([t.intervals[nom][0][t.agregat, t.index[c]] for c in claus])
        alt = np.array([t.intervals[nom][1][t.agregat, t.index[c]] for c in claus])
        dreta.bar(
            x + j * amplada,
            v,
            amplada,
            yerr=[v - baix, alt - v],
            capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": TEXT_SECUNDARI},
            color=PALETA[j % len(PALETA)],
            label=nom,
        )
    dreta.set_xticks(x + 0.4 - amplada / 2, [str(b) for b in PRESSUPOSTOS])
    dreta.set_xlabel("Alertes al dia")
    dreta.set_ylabel("Recall (mitjana entre plecs, IC 95 %)")
    dreta.set_title("Recall per pressupost")
    llegenda_dreta(dreta)
    desa_figura(fig, f"referencies{sufix}", "protocol")


def desa_sortides(t: Taula, noms, files_diferencies, resum, carpeta: Path, sufix: str) -> None:
    llarga = [
        {
            "model": nom,
            "plec": t.columnes[f],
            "metrica": clau,
            "punt": float(t.punts[nom][f, t.index[clau]]),
            "inferior": float(t.intervals[nom][0][f, t.index[clau]]),
            "superior": float(t.intervals[nom][1][f, t.index[clau]]),
        }
        for nom in noms
        for f in range(t.agregat + 1)
        for clau in t.claus
    ]
    pl.DataFrame(llarga).write_csv(carpeta / f"resultats_llargs{sufix}.csv")
    if files_diferencies:
        pl.DataFrame(files_diferencies).write_csv(carpeta / f"diferencies_aparellades{sufix}.csv")
    (carpeta / f"resum{sufix}.json").write_text(
        json.dumps(resum, indent=2) + "\n", encoding="utf-8"
    )


def informe_protocol(arguments: list[str]) -> int:
    """Tasca «bloc3 informe-protocol»: punts, bootstrap, diferències, figura i fitxers."""
    lector = argparse.ArgumentParser(prog="bloc3 informe-protocol")
    lector.add_argument("--models", nargs="+", default=MODELS_PER_DEFECTE)
    lector.add_argument("--referencia", default=None)
    lector.add_argument("--repliques", type=int, default=None)
    lector.add_argument("--hores-bloc-negatius", type=float, default=None)
    lector.add_argument("--sufix", default="")
    opcions = lector.parse_args(arguments)
    protocol = protocol_congelat()
    config = protocol["bootstrap"]
    referencia = opcions.referencia or opcions.models[0]
    repliques = opcions.repliques or int(config["repliques"])
    hores_bloc = opcions.hores_bloc_negatius or float(config["hores_bloc_negatius"])
    nivell = float(config["nivell"])
    ctx = construeix_context(amb_variables=False)
    plecs = fes_plecs(ctx.hores, protocol)
    pi_ref = float(protocol["referencia"]["pi_ref"])
    pi_ref_ach = float(protocol["referencia"]["pi_ref_ach"])
    dies = [plec.dies_prova for plec in plecs]
    particions, es_positiu = clusters_plecs([plec.prova for plec in plecs], ctx, hores_bloc)
    informe = Informe()
    capacitat = "/".join(str(int(n_alertes(d, ALERTES_REFERENCIA, 10**9))) for d in dies)
    informe(
        f"Protocol {ETIQUETA}: {len(plecs)} plecs, pi_ref {pi_ref:.6f}, capacitat {capacitat} "
        "alertes per plec, "
        f"clústers de positius {int(es_positiu.sum())} i de negatius {int((~es_positiu).sum())} "
        f"(bloc de {hores_bloc:g} h), {repliques} rèpliques"
    )
    models = {e: carrega_model(e, plecs, ctx, particions) for e in opcions.models}
    noms = list(models)

    def estadistic(nom, f, comptes):
        return models[nom]["puntuacions"][f].estadistics(
            comptes, pi_ref, dies[f], models[nom]["llindars"][f]
        )

    claus, punts = taula_punts(noms, len(plecs), estadistic)
    _, extraccions = executa_bootstrap(
        noms,
        len(plecs),
        estadistic,
        es_positiu,
        repliques,
        int(config["llavor"]),
        cada=max(repliques // 5, 1),
        avis=registre.info,
    )
    intervals = {n: interval(extraccions[n], nivell) for n in noms}
    columnes = [c["nom"] for c in protocol["plecs"]["talls"]] + ["mitjana"]
    t = Taula(claus, punts, intervals, columnes)
    informe("")
    informe("A. Plecs de prova i referències")
    for nom in noms:
        if nom.startswith(("random", "ach")):
            informe(
                f"  {nom}: AP estandarditzada {t.cella(nom, t.agregat, 'ap_std')}, recall "
                "normalitzat "
                f"a 240 {t.cella(nom, t.agregat, 'recall_normalitzat240')}"
            )
    seccio_principal(informe, t, noms, ctx, plecs, models, pi_ref_ach)
    seccions_operatives(informe, t, noms, ctx.noms_tipologies)
    files_diferencies = seccio_diferencies(informe, t, noms, referencia, extraccions, nivell)
    seccio_eficiencia(informe, t, noms, models)
    seccio_tram(informe, noms, models, ctx, plecs)
    carpeta = RUTA_INFORMES_PROTOCOL / ETIQUETA
    resum = {
        "protocol": ETIQUETA,
        "repliques": repliques,
        "hores_bloc_negatius": hores_bloc,
        "pi_ref": pi_ref,
        "referencia": referencia,
        "models": noms,
    }
    desa_sortides(t, noms, files_diferencies, resum, carpeta, opcions.sufix)
    informe.desa(carpeta / f"informe{opcions.sufix}.txt")
    figura(t, noms, referencia, models, pi_ref, plecs, opcions.sufix)
    registre.info(f"Escrit: {carpeta} (resultats, diferències, resum i informe) i la figura")
    return 0
