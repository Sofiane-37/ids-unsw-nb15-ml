# Détection d'intrusions réseau — UNSW-NB15

Master ISA, Python pour l'IA — Sofiane Bounedjar.
Classification binaire **Normal / Attaque** sur UNSW-NB15. Ce dépôt contient le code qui correspond au support d'oral (`docs/Support_oral.pdf`).

## Correspondance support d'oral → code

| Section du support | Où dans le code |
| --- | --- |
| 1. Le problème, dataset | `notebooks/01_exploration.ipynb` (chargement, tailles) |
| 2. Ce que montrent les données (NaN, doublons 38,6 %, 68 % / 55 % d'attaques, variables liées à la cible) | `notebooks/01_exploration.ipynb` |
| 3.1 Nettoyer avant de séparer (107 282 lignes, 51,8 %) | `notebooks/02_preparation.ipynb` §1, fonction `clean_data` de `libIDS.py` |
| 3.2 7 variables corrélées retirées (Spearman > 0,95) | `notebooks/02_preparation.ipynb` §2, fonction `analyze_correlations` |
| 3.3 Normalisation (F1 0,811 → 0,917) | `notebooks/02_preparation.ipynb` §3, fonction `build_preprocessor` |
| 4. Modèles, GridSearchCV, tableau des résultats | `notebooks/03_modeles.ipynb` → `results/comparaison_modeles.csv` |
| 4. Vérification doublons (F1 0,970 vs 0,939) | `notebooks/04_ablations_interpretation.ipynb` → `results/ablation_doublons.csv` |
| Figure 1 : matrice de confusion et importance des variables | `notebooks/04_ablations_interpretation.ipynb` → `figures/20_confusion_test.png`, `figures/22_importance_rf.png` |
| 5. Limites : fausses alarmes, `sttl = 254` | `notebooks/04_ablations_interpretation.ipynb` → `results/observation_sttl.csv` |

Le code calcule aussi, en plus de ce qui est présenté : un « test strict » (test officiel sans doublons ni lignes déjà vues à l'entraînement), la précision et l'AUC, et la courbe ROC.

## Installation

Python 3.10 ou plus.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données

Télécharger les deux fichiers `UNSW_NB15_training-set.csv` et `UNSW_NB15_testing-set.csv` (page UNSW-NB15 de l'UNSW Canberra, ou Kaggle) et les placer dans `data/`. Ils ne sont pas versionnés.

## Exécution

```bash
jupyter lab
```

Exécuter les notebooks **dans l'ordre** (le 04 relit les modèles écrits par le 03) :

1. `notebooks/01_exploration.ipynb` : exploration des données
2. `notebooks/02_preparation.ipynb` : nettoyage, corrélations, normalisation, encodage
3. `notebooks/03_modeles.ipynb` : 5 modèles + `GridSearchCV` (environ 3 minutes)
4. `notebooks/04_ablations_interpretation.ipynb` : vérifications et interprétation (environ 2 minutes)

Graine aléatoire : 42. Les résultats sont reproductibles : forêt aléatoire F1 = 0,942 (validation), 0,894 (test officiel).

## Protocole

Train officiel nettoyé → 80 % apprentissage / 20 % validation (stratifié) → réglage par `GridSearchCV` (3 plis, F1) sur l'apprentissage → modèle choisi sur la validation → test officiel utilisé seulement pour mesurer.

## Ce qui reste à faire

- Modèle multiclasse (10 types d'attaque)
- Sélection de variables par RFE
- Réglage du seuil de décision
- Analyse de l'écart validation → test (hypothèse de décalage de distribution, non démontrée)

## Outils utilisés

[À compléter : décrire honnêtement les outils d'assistance utilisés, selon les règles du cours.]
