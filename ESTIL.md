# Guia d'estil del projecte

Aquesta guia recull les decisions d'estil del repositori. Les proves de tests/test_estil.py en comproven automàticament les que es poden comprovar.

## Llengua

Els conceptes del domini es diuen en català (compte, import, parella, plec, alerta, llindar de capacitat) i els termes estàndard d'aprenentatge automàtic que coincideixen amb les biblioteques es mantenen en anglès (fit, predict, seed, threshold, booster).

Els identificadors (variables, funcions, classes i mòduls) no porten accents, però sí que poden portar ç: `calcula_empremta`, `llença_alerta`. Els noms de fitxer no porten ni accents ni ç, perquè git, els zip i alguns sistemes d'importació hi donen problemes: `llenca.py`.

Les columnes del CSV d'IBM es mantenen en anglès, en minúscules i amb guions baixos (`from_bank`, `amount_paid`, `payment_format`). Les variables del model tenen noms curts en català amb el prefix del grup (`g3_parella_n`), i un diccionari a part en dona l'etiqueta llegible per a les figures.

Els comentaris, les docstrings, els missatges de consola i els textos de les figures es fan en català amb accents i ç, en UTF-8.

## Números

El separador decimal és sempre el punt, també a les figures i a les taules de la memòria. No es fa servir cap separador de milers.

## Caràcters prohibits

Cap fitxer del repositori (codi, configuració, documentació ni sortides) no conté el guió llarg, la barra vertical ni línies fetes amb quatre o més signes d'igual. En conseqüència:

1. Les anotacions de tipus fan servir `Optional[...]` i `Union[...]` del mòdul typing, i no la forma amb la barra vertical. Per això ruff té desactivades les regles UP007 i UP045.
2. Les barres de progrés de tqdm fan servir el format de `tfm_aml.missatges.progres`, que no té barres verticals.
3. La documentació no fa servir taules de Markdown, perquè necessiten la barra vertical.

## Format del codi

1. Ruff formata i revisa el codi, amb línies de 100 caràcters com a màxim (`ruff format` i `ruff check`).
2. Les funcions públiques porten anotacions de tipus; les auxiliars, si ajuden a entendre-les.
3. Les docstrings segueixen el format de Google traduït: un resum d'una línia i, si cal, les seccions «Arguments», «Retorna» i «Errors».
4. Els comentaris expliquen el perquè de les decisions que no són evidents, amb la referència a l'entrada del registre (per exemple D5) quan el codi aplica una decisió registrada.
5. Les seccions dins d'un fitxer es marquen amb un comentari de títol (`# Variables del grup 3`), sense línies decoratives.
6. Les funcions són curtes (unes 40 línies com a màxim) i fan una sola cosa.

## Missatges i sortides

1. Els missatges fan servir el mòdul logging a través de `tfm_aml.missatges`; cada execució desa també un fitxer a logs/.
2. Els resultats s'escriuen amb una línia per element i text (per exemple «E3: AP estàndard 0.2496, precisió a 240 0.464, recall a 240 0.222»).
3. Les comprovacions s'escriuen amb l'estat entre claudàtors: [OK], [AVÍS], [ERROR] o [PENDENT].
4. Els fitxers CSV i JSON fan servir el punt decimal i UTF-8.

## Figures

Les llegendes van sempre fora de l'àrea del gràfic. Els eixos i els títols porten accents i ç. Cada figura es desa en PDF (per a LaTeX) i en PNG (per previsualitzar-la). Les figures es generen sempre amb codi, mai editant la imatge a mà.

L'estil comú és a `tfm_aml.memoria.estil` (`aplica_estil`, `llegenda_dreta`, `llegenda_sobre`, `llegenda_figura`, `eix_decimal` i `desa_figura`). La paleta categòrica és de vuit tons validats per a daltonisme i s'assigna sempre en el mateix ordre; el gris queda per a les categories residuals i les referències. Per coherència entre figures, el blau és el lícit o normal i el taronja l'il·lícit o implicat. Els eixos logarítmics fan servir etiquetes decimals (0.001, 10000) en lloc de potències de deu. Les figures llegeixen les taules desades, de manera que es pot canviar l'estil sense tornar a calcular res.

## Estructura i tasques

El paquet `tfm_aml` s'organitza per funcions. Les tasques s'executen amb `python -m tfm_aml <bloc> <tasca>` (o amb `.\tasks.ps1 <bloc> <tasca>` a Windows); sense arguments, es llisten totes.

Relació entre blocs i mòduls:

1. Bloc 0, entorn i estructura: `tfm_aml.entorn`, `tfm_aml.registre`.
2. Bloc 1, ingesta, tipus de canvi i tipologies: `tfm_aml.dades`.
3. Bloc 2, anàlisi exploratòria: `tfm_aml.eda`.
4. Bloc 3, disseny experimental i protocol: `tfm_aml.avaluacio`.
5. Bloc 4, variables i comprovació de fuites: `tfm_aml.variables`.
6. Blocs 5 a 8, models E0 a E6: `tfm_aml.models`.
7. Bloc 9, explicabilitat: `tfm_aml.explicabilitat`.
8. Bloc 10, plataforma: `tfm_aml.plataforma`.
9. Bloc 11, figures, taules i lliurament: `tfm_aml.memoria`.

## Git

Cada bloc es fa en una branca pròpia (`bloc-01`, `bloc-02`...) que es fusiona a main quan supera les comprovacions de paritat. Els missatges dels commits són en català, amb el format «Bloc N: què s'ha fet i el resultat principal». Les dades i els instal·ladors no van mai al git.

## Preregistres

Les decisions es registren a configs/registre.yaml abans d'executar res. Cada entrada es tanca amb `python -m tfm_aml bloc0 registra`, que hi posa la data i l'empremta SHA-256, i a partir d'aquell moment no es pot modificar. Les entrades que reprodueixen preregistres del repositori antic porten la data i el commit originals.
