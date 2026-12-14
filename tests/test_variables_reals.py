"""Comprovacions sobre les sortides reals del Bloc 4a (s'ometen si encara no s'han generat)."""

import json

import pytest

from tfm_aml.variables import especificacio
from tfm_aml.variables.fuites import RUTA_FUITES

pytestmark = pytest.mark.skipif(
    not RUTA_FUITES.exists(), reason="Executa primer «python -m tfm_aml bloc4 tot»"
)


def test_finestres_i_mida_de_la_matriu():
    s = especificacio.carrega()
    assert s["grup2"]["finestres"] == ["1h", "6h", "24h"]
    assert s["grup2"]["finestres_admissibles"] == ["1h", "6h", "24h"]
    assert s["matriu"]["files"] == 5078345 and s["matriu"]["variables"] == 50
    assert s["estat"] == "fuites_comprovades"


def test_proves_de_fuita_sense_cap_falla():
    informe = json.loads(RUTA_FUITES.read_text(encoding="utf-8"))
    assert informe["falles"] == []
    assert informe["truncament"]["diferents"] == []
    assert informe["truncament"]["diferents_desada"] == []
    assert sorted(informe["univariant"]["revisar"]) == sorted(
        ["g1_format", "g3_parella_n", "g3_parella_recencia", "g3_cicles2_24h"]
    )
    assert len(informe["psi"]["revisar"]) == 16
