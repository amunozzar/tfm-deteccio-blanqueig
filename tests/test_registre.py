"""Proves del registre de desviacions i preregistres."""

import copy

import pytest

from tfm_aml import registre as reg

ENTRADA = {
    "id": "DX",
    "titol": "Prova",
    "data_original": None,
    "commit_original": None,
    "canvi": "Un canvi amb accents i ç.",
    "motiu": "Un motiu.",
    "impacte": "Cap.",
    "regles": {"R1": "Una regla."},
    "prediccions": {"P1": "Una predicció. Probabilitat 0.50."},
}


def escriu_registre(ruta, entrades):
    ruta.write_text("# Capçalera de prova\n", encoding="utf-8")
    reg.escriu(entrades, ruta)


def test_l_empremta_es_determinista_i_no_depen_de_l_ordre_de_les_claus():
    invertida = dict(reversed(list(ENTRADA.items())))
    assert reg.calcula_empremta(ENTRADA) == reg.calcula_empremta(invertida)


def test_tancar_afegeix_data_i_empremta_i_l_entrada_queda_correcta():
    entrades = [copy.deepcopy(ENTRADA)]
    assert reg.tanca(entrades, avui="2026-12-13") == ["DX"]
    assert entrades[0]["data_registre"] == "2026-12-13"
    assert reg.classifica(entrades)["tancades"] == ["DX"]


def test_un_canvi_despres_de_tancar_es_detecta(tmp_path):
    entrades = [copy.deepcopy(ENTRADA)]
    reg.tanca(entrades, avui="2026-12-13")
    entrades[0]["regles"]["R1"] = "Una regla canviada."
    assert reg.classifica(entrades)["alterades"] == ["DX"]
    ruta = tmp_path / "registre.yaml"
    escriu_registre(ruta, entrades)
    with pytest.raises(SystemExit, match="ha canviat"):
        reg.assegura_registrada("DX", ruta)


def test_escriure_i_tornar_a_llegir_conserva_l_empremta_i_la_capcalera(tmp_path):
    entrades = [copy.deepcopy(ENTRADA)]
    reg.tanca(entrades, avui="2026-12-13")
    ruta = tmp_path / "registre.yaml"
    escriu_registre(ruta, entrades)
    assert ruta.read_text(encoding="utf-8").startswith("# Capçalera de prova")
    assert reg.assegura_registrada("DX", ruta)["data_registre"] == "2026-12-13"


def test_una_entrada_pendent_o_inexistent_atura_l_execucio(tmp_path):
    ruta = tmp_path / "registre.yaml"
    escriu_registre(ruta, [copy.deepcopy(ENTRADA)])
    with pytest.raises(SystemExit, match="encara no està tancada"):
        reg.assegura_registrada("DX", ruta)
    with pytest.raises(SystemExit, match="no és al registre"):
        reg.assegura_registrada("DY", ruta)


def test_entrades_incompletes_i_identificadors_repetits():
    incompleta = {"id": "DZ", "titol": "Sense la resta de camps"}
    assert reg.classifica([incompleta])["incompletes"] == ["DZ"]
    assert reg.identificadors_repetits([ENTRADA, ENTRADA]) == ["DX"]


def test_el_registre_del_projecte_esta_tancat_i_intacte():
    entrades = reg.llegeix()
    grups = reg.classifica(entrades)
    assert not grups["alterades"], f"Entrades alterades: {grups['alterades']}"
    assert not grups["incompletes"], f"Entrades incompletes: {grups['incompletes']}"
    assert not grups["pendents"], "Hi ha entrades pendents: executa «bloc0 registra»."
    assert not reg.identificadors_repetits(entrades)
    assert reg.assegura_registrada("D0")
