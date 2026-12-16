"""Proves de les regles de D21 (Bloc 7b)."""

from tfm_aml.models import decisions_gnn


class Falses:
    def __init__(self, valors):
        self.valors = valors

    def familia(self, model):
        punts = self.valors[model]
        return {
            "mitjana": sum(punts) / len(punts),
            "soroll": max(punts) - min(punts),
            "punts": punts,
        }


def test_les_regles_de_d21():
    f = Falses(
        {
            "e2": [0.06, 0.07, 0.065],
            "e4_s6": [0.48, 0.49, 0.47],
            "e4_gfp_alea": [0.53, 0.54, 0.52],
            "e5": [0.30, 0.31, 0.29],
        }
    )
    r, linies = decisions_gnn.regles_d21(f)
    assert r["D21 regla J"] == "millor"
    assert r["D21 regla K"] == "pitjor"
    assert r["D21 regla L"] == "pitjor"
    assert sum(linia.startswith("  regla") for linia in linies) == 3
    f.valors["e5"] = [0.47, 0.49, 0.48]
    assert decisions_gnn.regles_d21(f)[0]["D21 regla K"] is None


def test_les_regles_de_d22():
    f = Falses(
        {
            "e4_s6": [0.48, 0.49, 0.47],
            "e4_gfp_alea": [0.53, 0.54, 0.52],
            "e5": [0.30, 0.31, 0.29],
            "e5b": [0.31, 0.32, 0.30],
            "e6": [0.42, 0.43, 0.41],
        }
    )
    r, linies = decisions_gnn.regles_d22(f)
    assert r["D22 regla N"] == "millor"
    assert r["D22 regla O"] == "pitjor" and r["D22 regla P"] == "pitjor"
    assert r["D22 regla Q"] is None
    assert sum(linia.startswith("  regla") for linia in linies) == 4
