"""Bloc 2: paritat de les xifres de l'EDA amb el projecte antic.

Cada taula antiga es tradueix abans de comparar-la: es reanomenen les columnes i els valors de
text (train passa a entrenament, fmt a payment_format...) amb un únic diccionari, i les dues
taules s'ordenen per les mateixes claus, perquè l'ordre de les files de moltes agregacions no
és determinista. Les figures no es comparen: canvien d'estil expressament.

Dos fitxers tenen una excepció documentada a l'entrada D16 del registre i es comparen amb una
regla pròpia; el resultat surt com a [AVÍS] perquè l'excepció quedi a la vista:

1. El minut amb més transaccions de cada dia: en cas d'empat, l'antic en triava un a l'atzar.
   S'accepta el minut antic si, amb les dades noves, té el mateix nombre de transaccions que el
   màxim del dia.
2. El cribratge de dreceres: el fitxer antic es va generar abans d'afegir la marca «enriquida»
   al codi antic. La marca antiga es recalcula amb la mateixa regla a partir de les xifres del
   propi fitxer antic, que han de coincidir exactament amb les noves.
"""

import json
from pathlib import Path
from typing import Any, Optional

import polars as pl

from tfm_aml import missatges
from tfm_aml.configuracio import ruta_antic
from tfm_aml.dades.ingesta import RUTA_TRANSACCIONS
from tfm_aml.eda.camuflatge import decideix_marca
from tfm_aml.eda.comu import RUTA_EDA
from tfm_aml.eda.temporal import REGLA_POLITICA
from tfm_aml.paritat import Resultat, compara_diccionaris, compara_taules
from tfm_aml.registre import assegura_registrada

registre = missatges.obte(__name__)

BARRA_VERTICAL = chr(124)  # separador de llistes de l'antic, que la guia d'estil no admet
REGLA_ANTIGA = "A si el tram final < 1% dels positius de test; si no, C (A + vista neta)"

# Nom antic de cada columna, clau o valor i el seu nom nou.
NOMS = {
    # Columnes de la taula d'anàlisi
    "y": "is_laundering",
    "ts": "timestamp",
    "fmt": "payment_format",
    "cur_paid": "payment_currency",
    "cur_recv": "receiving_currency",
    "split": "particio",
    "tail": "tram_final",
    "day": "dia",
    "hour": "hora",
    "dow": "dia_setmana",
    "same_bank": "mateix_banc",
    "cross_cur": "moneda_diferent",
    "self_loop": "autobucle",
    "log_amt": "log_import",
    "typology": "tipologia",
    # Particions i vistes
    "train": "entrenament",
    "val": "validacio",
    "test": "prova",
    "test_full": "prova",
    "test_core": "prova_nucli",
    "test_tail": "prova_tram_final",
    "all_core": "nucli",
    "train->val": "entrenament->validacio",
    "train->test_full": "entrenament->prova",
    "train->test_core": "entrenament->prova_nucli",
    "C_vista_neta_de_test": "C_vista_neta_de_prova",
    # Recomptes i quotes
    "len": "n",
    "n_pos": "n_positius",
    "prev": "prevalenca",
    "prevalence": "prevalenca",
    "share": "quota",
    "lift_vs_global": "lift_global",
    "share_of_positives": "quota_positius",
    "coverage": "cobertura",
    "min": "minim",
    "max": "maxim",
    "mean": "mitjana",
    "median": "mediana",
    # C1 qualitat
    "check": "comprovacio",
    "pct_total": "percentatge_total",
    "n_licit": "n_licites",
    "n_illicit": "n_illicites",
    "prev_in_group": "prevalenca_grup",
    "autobucle (src == dst)": "autobucle (origen igual a destí)",
    "amt_paid <= 0": "import pagat <= 0",
    "amt_recv <= 0": "import rebut <= 0",
    "amt_paid < 0.01": "import pagat < 0.01",
    "n_duplicate_groups": "grups_duplicats",
    "n_extra_rows": "files_sobrants",
    "n_rows_in_duplicate_groups": "files_en_grups_duplicats",
    "n_positive_rows_in_duplicate_groups": "positius_en_grups_duplicats",
    "n_groups_with_contradictory_labels": "grups_amb_etiquetes_contradictories",
    "acc": "codi_compte",
    "banks": "bancs",
    "as_int": "com_a_enter",
    "bucket": "tram",
    "rel_spread": "dispersio_relativa",
    # C2 etiquetes
    "n_attempts": "n_intents",
    "n_tx_p50": "n_transaccions_p50",
    "span_h_p50": "durada_h_p50",
    "span_h_p95": "durada_h_p95",
    "span_h_max": "durada_h_maxima",
    "n_cross_cliff": "n_creuen_tall",
    "value": "valor",
    "covered": "amb_tipologia",
    # C3 temporal
    "n_tx": "n_transaccions",
    "split_ini": "particio_inici",
    "split_fi": "particio_final",
    "ts_min": "marca_minima",
    "ts_max": "marca_maxima",
    "share_licit": "quota_licites",
    "share_illicit": "quota_illicites",
    "view": "vista",
    "k_per_day": "alertes_dia",
    "ceiling_recall": "sostre_recall",
    "mean_pos_per_day": "positius_dia_mitjana",
    "n_days": "n_dies",
    "days_with_volume_below_k": "dies_volum_inferior_k",
    "t_cliff": "tall_final",
    "tail_rows": "files_tram_final",
    "tail_positives": "positius_tram_final",
    "tail_share_of_all_positives": "quota_tram_positius_totals",
    "tail_share_of_test_positives": "quota_tram_positius_prova",
    "tail_share_of_test_rows": "quota_tram_files_prova",
    "spearman_core_days": "spearman_dies_nucli",
    "jsd_hour_of_day_licit_vs_illicit": "jsd_hora_licites_illicites",
    "ties": "empats",
    "n_minutes_with_tx": "minuts_amb_transaccions",
    "n_minutes_in_range": "minuts_del_periode",
    "tx_per_minute_mean": "transaccions_minut_mitjana",
    "tx_per_minute_p50": "transaccions_minut_p50",
    "tx_per_minute_p95": "transaccions_minut_p95",
    "tx_per_minute_max": "transaccions_minut_maxim",
    "share_tx_sharing_minute": "quota_minut_compartit",
    "decision_rule": "regla_decisio",
    "recommended_policy": "politica_recomanada",
    REGLA_ANTIGA: REGLA_POLITICA,
    # C3b deriva
    "population": "poblacio",
    "pair": "parella",
    "metric": "metrica",
    "all": "totes",
    "licit": "licites",
    # C4 xarxa
    "feature": "variable",
    "n_impl": "n_implicats",
    "n_norm": "n_normals",
    "median_impl": "mediana_implicats",
    "median_norm": "mediana_normals",
    "ks_D": "ks_d",
    "mw_p": "p_mann_whitney",
    "effect_size_vd": "mida_efecte",
    "n_out": "n_sortints",
    "n_in": "n_entrants",
    "n_cp_out": "n_contraparts_sortints",
    "n_cp_in": "n_contraparts_entrants",
    "sum_out": "suma_sortints",
    "sum_in": "suma_entrants",
    "in_out_ratio": "rao_entrada_sortida",
    "share_zero": "quota_zero",
    "top1pct_share_of_out_tx": "quota_top1_transaccions_sortints",
    # C5a artefactes
    "n_dec": "n_decimals",
    "share_integer": "quota_enters",
    "share_mult100": "quota_multiples_100",
    "share_mult1000": "quota_multiples_1000",
    "share_gap0": "quota_interval_zero",
    "share_same_amt_prev": "quota_mateix_import_anterior",
    "gap_cv": "cv_interval",
    "amt_cv": "cv_import",
    "same_amt_share": "quota_mateix_import",
    "mad_licit_full": "mad_licites",
    "mad_illicit": "mad_illicites",
    "null_mad_p05": "nul_mad_p05",
    "null_mad_p50": "nul_mad_p50",
    "null_mad_p95": "nul_mad_p95",
    "illicit_mad_percentile_in_null": "percentil_illicites_nul",
    "digit_share_licit": "quota_digits_licites",
    "digit_share_illicit": "quota_digits_illicites",
    # C5b camuflatge
    "n_implicated": "n_implicats",
    "frac_illicit_incident_quantiles": "quantils_fraccio_illicites",
    "share_accounts_all_incident_illicit": "quota_comptes_totes_illicites",
    "share_accounts_majority_licit": "quota_comptes_majoria_licites",
    "tx_incident_to_implicated": "transaccions_incidents_implicats",
    "share_illicit_among_those_tx": "quota_illicites_incidents",
    "n_edges": "n_arestes",
    "giant_component_share_of_nodes": "quota_nodes_component_gegant",
    "n_illicit_components": "n_components_illicits",
    "illicit_component_size_p50": "mida_component_illicit_p50",
    "illicit_component_size_p95": "mida_component_illicit_p95",
    "illicit_component_size_max": "mida_component_illicit_maxima",
    "share_illicit_nodes_in_giant_component": "quota_nodes_illicits_component_gegant",
    "n_attempts_in_train": "n_intents_entrenament",
    "auc_sym": "auc_simetrica",
    "binary": "binaria",
    "n_group": "n_grup",
    "group_lift": "lift_grup",
    "share_pos_in_group": "quota_positius_grup",
    "flag": "marca",
    "gap_min_src": "interval_origen_min",
    # C6 regles
    "r1_amt_usd_p995": "r1_import_usd_p995",
    "r2_band_usd": "r2_franja_usd",
    "r3_n_out_24h_p995": "r3_n_sortints_24h_p995",
    "r4_n_in_24h_p995": "r4_n_entrants_24h_p995",
    "r5_risk_formats": "r5_formats_risc",
    "rule": "regla",
    "alerts": "alertes",
    "alerts_per_day": "alertes_dia",
    "precision": "precisio",
    "r1_high_amount": "r1_import_alt",
    "r2_structuring": "r2_estructuracio",
    "r3_out_velocity": "r3_velocitat_sortida",
    "r4_in_velocity": "r4_velocitat_entrada",
    "r5_risk_format": "r5_format_risc",
    "any_rule": "alguna_regla",
    "two_or_more": "dues_o_mes",
    "AP(n_fired)": "AP(n_regles)",
    # C7 seguiment
    "share_multi_split": "quota_diverses_particions",
    "ratio_h0_h1": "rao_h0_h1",
}
# Prefixos dels indicadors del cribratge de dreceres.
PREFIXOS = {"fmt=": "payment_format=", "cur_paid=": "payment_currency="}

# (fitxer antic, fitxer nou, claus per ordenar les files; None si és un JSON)
COMPARACIONS: list[tuple[str, str, Optional[list[str]]]] = [
    ("c1_checks.csv", "qualitat/comprovacions.csv", ["comprovacio"]),
    ("c1_duplicates.json", "qualitat/duplicats.json", None),
    ("c1_amounts_by_class.csv", "qualitat/imports_per_classe.csv", ["is_laundering"]),
    (
        "c1_format_by_crosscur.csv",
        "qualitat/format_per_moneda_diferent.csv",
        ["payment_format", "moneda_diferent"],
    ),
    ("c1_accounts_multi_bank.csv", "qualitat/comptes_en_diversos_bancs.csv", ["codi_compte"]),
    ("c1_bank_collisions.csv", "qualitat/col_lisions_bancs.csv", ["com_a_enter"]),
    ("c1_bitcoin_rate.csv", "qualitat/preu_bitcoin.csv", ["tram"]),
    *[
        (f"c2_prev_by_{antic}.csv", f"etiquetes/prevalenca_per_{nou}.csv", [nou])
        for antic, nou in [
            ("split", "particio"),
            ("tail", "tram_final"),
            ("fmt", "payment_format"),
            ("cur_paid", "payment_currency"),
            ("cur_recv", "receiving_currency"),
            ("cross_cur", "moneda_diferent"),
            ("same_bank", "mateix_banc"),
            ("self_loop", "autobucle"),
            ("dow", "dia_setmana"),
        ]
    ],
    ("c2_typology.csv", "etiquetes/tipologies.csv", ["tipologia"]),
    ("c2_typology_by_split.csv", "etiquetes/tipologies_per_particio.csv", ["tipologia"]),
    ("c2_typology_by_day.csv", "etiquetes/tipologies_per_dia.csv", ["tipologia"]),
    ("c2_typology_in_tail.csv", "etiquetes/tipologies_tram_final.csv", ["tipologia"]),
    ("c2_attempt_span.csv", "etiquetes/durada_intents.csv", ["tipologia"]),
    (
        "c2_uncovered_profile.csv",
        "etiquetes/perfil_sense_tipologia.csv",
        ["variable", "valor", "amb_tipologia"],
    ),
    ("c2_summary.json", "etiquetes/resum.json", None),
    ("c3_per_day.csv", "temporal/per_dia.csv", ["dia"]),
    ("c3_core_vs_tail.csv", "temporal/nucli_i_tram_final.csv", ["particio", "tram_final"]),
    ("c3_hour_of_day.csv", "temporal/perfil_horari.csv", ["hora"]),
    ("c3_tail_policies.csv", "temporal/politiques_tram_final.csv", ["vista", "particio"]),
    ("c3_budget_ceiling.csv", "temporal/sostre_pressupost.csv", ["vista", "alertes_dia"]),
    ("c3_summary.json", "temporal/resum.json", None),
    *[
        (
            f"c3b_drift_long{antic}.csv",
            f"deriva/deriva_llarga_arrencada{hores}h.csv",
            ["poblacio", "parella", "variable", "metrica"],
        )
        for antic, hores in [("", 0), ("_bi24", 24)]
    ],
    *[
        (
            f"c3b_drift{antic}.csv",
            f"deriva/deriva_arrencada{hores}h.csv",
            ["poblacio", "variable", "metrica"],
        )
        for antic, hores in [("", 0), ("_bi24", 24)]
    ],
    ("c4_degree_summary.json", "xarxa/resum_graus.json", None),
    ("c4_implicated_vs_normal.csv", "xarxa/implicats_vs_normals.csv", ["variable"]),
    ("c5a_decimals.csv", "artefactes/decimals.csv", ["is_laundering", "n_decimals"]),
    ("c5a_round_amounts.csv", "artefactes/imports_rodons.csv", ["is_laundering"]),
    ("c5a_benford.json", "artefactes/benford.json", None),
    ("c5a_gaps_by_class.csv", "artefactes/intervals_per_classe.csv", ["is_laundering"]),
    ("c5a_account_regularity.csv", "artefactes/regularitat_comptes.csv", ["variable"]),
    ("c5b_camouflage.json", "camuflatge/camuflatge.json", None),
    ("c5b_isolation.json", "camuflatge/aillament.json", None),
    ("c5b_shortcut_screen.csv", "camuflatge/cribratge_dreceres.csv", ["variable"]),
    ("c6_thresholds.json", "regles/llindars.json", None),
    ("c6_rules_baseline.csv", "regles/linia_base_regles.csv", ["particio", "regla"]),
    ("c7_fmt_by_day.csv", "seguiment/format_per_dia.csv", ["dia"]),
    (
        "c7_currency_by_split.csv",
        "seguiment/moneda_per_particio.csv",
        ["payment_currency", "particio"],
    ),
    ("c7_attempts_across_splits.csv", "seguiment/intents_entre_particions.csv", ["tipologia"]),
    ("c7b_busiest_minute_by_day.csv", "seguiment/minut_mes_carregat_per_dia.csv", ["dia"]),
    ("c7b_hour0_by_day.csv", "seguiment/hora0_per_dia.csv", ["dia"]),
    (
        "c7b_prevalence_after_burnin.csv",
        "seguiment/prevalenca_despres_arrencada.csv",
        ["particio", "tram_final"],
    ),
]
SORTIDES_NOVES = [
    "temporal/per_hora.csv",
    "xarxa/distribucio_graus.csv",
    "seguiment/primeres_hores_dia1.csv",
    "seguiment/minuts_mes_carregats.csv",
    "seguiment/perfil_horari_sense_dia1.csv",
    "seguiment/autobucles_per_format.csv",
    "seguiment/riyal_per_tipologia.csv",
    "seguiment/resum.json",
]


def tradueix_text(valor: str) -> str:
    valor = NOMS.get(valor, valor).replace(BARRA_VERTICAL, ";")
    for antic, nou in PREFIXOS.items():
        if valor.startswith(antic):
            return nou + valor[len(antic) :]
    return valor


def tradueix_taula(taula: pl.DataFrame) -> pl.DataFrame:
    """Reanomena columnes i tradueix els valors de text d'una taula antiga."""
    taula = taula.rename({c: tradueix_text(c) for c in taula.columns})
    textos = [c for c, tipus in taula.schema.items() if tipus == pl.String]
    return taula.with_columns(
        pl.col(c).map_elements(tradueix_text, return_dtype=pl.String) for c in textos
    )


def tradueix_valor(valor: Any) -> Any:
    """Tradueix claus i textos d'un JSON antic, també dins de diccionaris i llistes niats."""
    if isinstance(valor, dict):
        return {tradueix_text(k): tradueix_valor(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [tradueix_valor(v) for v in valor]
    if isinstance(valor, str):
        return tradueix_text(valor)
    return valor


def ordena_llistes_text(valor: Any) -> Any:
    """Ordena les llistes de textos (l'antic les escrivia en l'ordre d'una agregació)."""
    if isinstance(valor, dict):
        return {k: ordena_llistes_text(v) for k, v in valor.items()}
    if isinstance(valor, list) and all(isinstance(v, str) for v in valor):
        return sorted(valor)
    return valor


Estat = tuple[str, str]  # (OK, AVÍS o ERROR; detall)
ENTRADA_EXCEPCIONS = "D16"


def estat(resultat: Resultat) -> Estat:
    correcte, detall = resultat
    return ("OK" if correcte else "ERROR"), detall


def llegeix_taules(antic: Path, nou: Path, claus: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    vella = tradueix_taula(pl.read_csv(antic, infer_schema_length=None))
    nova = pl.read_csv(nou, infer_schema_length=None)
    return vella.sort(claus), nova.sort(claus)


def compara_minut_carregat(antic: Path, nou: Path, claus: list[str]) -> Estat:
    """Excepció 1 de D16: el minut antic és vàlid si també és un màxim del dia."""
    vella, nova = llegeix_taules(antic, nou, claus)
    correcte, detall = compara_taules(nova.drop("timestamp"), vella.drop("timestamp"), {})
    if not correcte:
        return "ERROR", detall
    diferents = vella.filter(pl.col("timestamp") != nova["timestamp"])
    if diferents.is_empty():
        return "OK", f"{nova.height} files i {nova.width} columnes coincideixen"
    per_minut = (
        pl.read_parquet(RUTA_TRANSACCIONS, columns=["timestamp"])
        .group_by("timestamp")
        .agg(pl.len().cast(pl.Int64).alias("n_minut"))
        .with_columns(pl.col("timestamp").cast(pl.String))
    )
    marques = diferents.with_columns(
        pl.col("timestamp").str.to_datetime().cast(pl.String).alias("clau")
    )
    revisades = marques.join(per_minut, left_on="clau", right_on="timestamp", how="left")
    if not revisades["n_minut"].eq_missing(revisades["n"]).all():
        return "ERROR", "algun minut antic no és un màxim del seu dia"
    dies = ", ".join(str(d) for d in revisades["dia"].to_list())
    return (
        "AVÍS",
        f"empat en {revisades.height} dies ({dies}); el nou tria el minut més primerenc (D16)",
    )


def nom_marca(marca: str) -> str:
    return f"«{marca}»" if marca else "sense marca"


def compara_cribratge(antic: Path, nou: Path, claus: list[str]) -> Estat:
    """Excepció 2 de D16: la marca antiga es recalcula amb la regla del codi antic."""
    vella, nova = llegeix_taules(antic, nou, claus)
    correcte, detall = compara_taules(nova.drop("marca"), vella.drop("marca"), {})
    if not correcte:
        return "ERROR", detall
    recalculades = [
        decideix_marca(fila, fila["ap"] / fila["lift_ap"]) for fila in vella.iter_rows(named=True)
    ]
    vella = vella.with_columns(
        pl.col("marca").fill_null("").alias("marca_antiga"),
        pl.Series("marca", recalculades, dtype=pl.String),
    )
    nova = nova.with_columns(pl.col("marca").fill_null(""))
    if not vella["marca"].equals(nova["marca"]):
        return "ERROR", "la marca recalculada no coincideix amb la nova"
    canviades = vella.filter(pl.col("marca") != pl.col("marca_antiga"))
    if canviades.is_empty():
        return "OK", f"{nova.height} files i {nova.width} columnes coincideixen"
    detall = ", ".join(
        f"{f['variable']} ({nom_marca(f['marca_antiga'])} a l'antic, {nom_marca(f['marca'])} amb "
        "la regla)"
        for f in canviades.iter_rows(named=True)
    )
    return "AVÍS", f"marques antigues desactualitzades: {detall} (D16)"


EXCEPCIONS = {
    "seguiment/minut_mes_carregat_per_dia.csv": compara_minut_carregat,
    "camuflatge/cribratge_dreceres.csv": compara_cribratge,
}


def compara_fitxer(antic: Path, nou: Path, claus: Optional[list[str]]) -> Estat:
    """Compara un fitxer antic (traduït) amb el nou: taules si hi ha claus, JSON si no."""
    if not antic.is_file():
        return "ERROR", f"no existeix {antic}"
    if not nou.is_file():
        return "ERROR", f"no existeix {nou}; cal executar «bloc2 tot»"
    if claus is None:
        vell = ordena_llistes_text(tradueix_valor(json.loads(antic.read_text(encoding="utf-8"))))
        actual = ordena_llistes_text(json.loads(nou.read_text(encoding="utf-8")))
        return estat(compara_diccionaris(actual, vell, {}))
    vella, nova = llegeix_taules(antic, nou, claus)
    if set(claus) - set(vella.columns) or set(claus) - set(nova.columns):
        return "ERROR", f"falten les columnes clau {claus}"
    return estat(compara_taules(nova, vella, {}))


def missatge_final(errors: int, avisos: int) -> str:
    if errors:
        return f"Fitxers amb diferències: {errors} de {len(COMPARACIONS)}. Regla R4: cal aturar-se."
    if avisos:
        return (
            f"Paritat exacta amb el projecte antic en {len(COMPARACIONS)} fitxers, "
            f"amb {avisos} excepcions documentades a {ENTRADA_EXCEPCIONS}."
        )
    return f"Paritat exacta amb el projecte antic en {len(COMPARACIONS)} fitxers."


def paritat(arguments: list[str]) -> int:
    """Tasca «bloc2 paritat»: compara les xifres de l'EDA amb les del projecte antic."""
    assegura_registrada(ENTRADA_EXCEPCIONS)
    antic = ruta_antic() / "reports" / "eda"
    if not antic.is_dir():
        registre.info(f"[ERROR] No es troba l'EDA del projecte antic a {antic}.")
        return 1
    recompte = {"OK": 0, "AVÍS": 0, "ERROR": 0}
    for fitxer_antic, fitxer_nou, claus in COMPARACIONS:
        compara = EXCEPCIONS.get(fitxer_nou, compara_fitxer)
        resultat, detall = compara(antic / fitxer_antic, RUTA_EDA / fitxer_nou, claus)
        recompte[resultat] += 1
        registre.info(f"[{resultat}] {fitxer_nou}: {detall}")
    noves = sum((RUTA_EDA / f).is_file() for f in SORTIDES_NOVES)
    registre.info(f"Sortides noves sense equivalent antic: {noves} de {len(SORTIDES_NOVES)}")
    registre.info(missatge_final(recompte["ERROR"], recompte["AVÍS"]))
    return 1 if recompte["ERROR"] else 0
