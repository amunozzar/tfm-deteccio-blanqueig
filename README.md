# Detecció de blanqueig de capitals

Treball Final del Màster en Data Science de la UOC (Ainhoa Muñoz Zarate). Detecció de transaccions de blanqueig de capitals amb el conjunt sintètic IBM AML HI-Small (Altman et al., 2023): un motor de regles, models tabulars (regressió logística i XGBoost amb grups de variables acumulatius), variables de graf, xarxes neuronals de grafs, explicabilitat de les alertes i una plataforma que processa les transaccions en microlots.

## Instal·lació

Cal Python 3.13 i, per entrenar a la GPU, una targeta NVIDIA amb un controlador que admeti CUDA 13.

```powershell
py -V:3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
.\tasks.ps1 bloc0 entorn
```

Les dades no són al repositori. Es descarreguen de Kaggle (IBM Transactions for Anti Money Laundering) i els fitxers HI-Small_Trans.csv i HI-Small_Patterns.txt es copien a data/raw.

## Ús

`python -m tfm_aml` llista totes les tasques, i `python -m tfm_aml <bloc> <tasca>` n'executa una. La guia d'estil i la relació entre blocs i mòduls són a [ESTIL.md](ESTIL.md).

## Referència de les dades

Altman, E., Blanuša, J., von Niederhäusern, L., Egressy, B., Anghel, A. i Atasu, K. (2023). Realistic synthetic financial transactions for anti-money laundering models. *Advances in Neural Information Processing Systems, 36* (Datasets and Benchmarks Track). https://arxiv.org/abs/2306.16424

## Llicència

El codi es distribueix amb la llicència MIT. Les dades d'IBM tenen la seva pròpia llicència i no es redistribueixen.
