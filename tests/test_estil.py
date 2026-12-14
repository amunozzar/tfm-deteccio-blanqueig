"""Comprovacions automàtiques de la guia d'estil (ESTIL.md)."""

from pathlib import Path

from tfm_aml.configuracio import ARREL

EXTENSIONS = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".ps1",
    ".txt",
    ".cfg",
    ".ini",
    ".csv",
    ".json",
}
CARPETES_EXCLOSES = {".venv", ".git", "data", "logs", "__pycache__", ".pytest_cache", ".ruff_cache"}
GUIO_LLARG = chr(8212)
# També es tracten com a guions llargs el guió mitjà i el signe menys tipogràfic.
GUIONS = {"guió llarg": chr(8212), "guió mitjà": chr(8211), "signe menys": chr(8722)}
BARRA_VERTICAL = chr(124)
IGUALS = "=" * 4


def fitxers_del_projecte() -> list[Path]:
    fitxers = []
    for ruta in ARREL.rglob("*"):
        relativa = ruta.relative_to(ARREL)
        if any(part in CARPETES_EXCLOSES or part.endswith(".egg-info") for part in relativa.parts):
            continue
        if ruta.is_file() and not ruta.name.startswith("install_block"):
            fitxers.append(ruta)
    return fitxers


def fitxers_de_text() -> list[Path]:
    return [ruta for ruta in fitxers_del_projecte() if ruta.suffix in EXTENSIONS]


def test_hi_ha_fitxers_per_revisar():
    assert len(fitxers_de_text()) > 10


def test_els_fitxers_de_text_son_utf8():
    for ruta in fitxers_de_text():
        ruta.read_bytes().decode("utf-8")


def test_cap_fitxer_conte_caracters_prohibits():
    trobats = []
    for ruta in fitxers_de_text():
        text = ruta.read_text(encoding="utf-8")
        for nom, caracter in (*GUIONS.items(), ("barra vertical", BARRA_VERTICAL)):
            if caracter in text:
                trobats.append(f"{ruta.relative_to(ARREL)}: {nom}")
        if IGUALS in text:
            trobats.append(f"{ruta.relative_to(ARREL)}: línia de signes d'igual")
    assert not trobats, "\n".join(trobats)


def test_els_noms_de_fitxer_son_ascii():
    no_ascii = [str(r.relative_to(ARREL)) for r in fitxers_del_projecte() if not r.name.isascii()]
    assert not no_ascii, no_ascii


def test_el_format_de_progres_no_te_barres_verticals():
    from tfm_aml.missatges import FORMAT_PROGRES

    assert BARRA_VERTICAL not in FORMAT_PROGRES


def test_les_figures_fan_servir_el_signe_menys_ascii():
    from tfm_aml.memoria.estil import aplica_estil, plt

    aplica_estil()
    assert plt.rcParams["axes.unicode_minus"] is False
