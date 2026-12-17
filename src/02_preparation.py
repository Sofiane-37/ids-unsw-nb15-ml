# %% [markdown]
# # 02 — Préparation des données et analyse multivariée
# Étape 3 du sujet : nettoyage, corrélations, normalisation, valeurs manquantes et encodage.
# **Règle suivie :** le test n'est jamais utilisé pour décider d'un pré-traitement.

# %%
# --- Démarrage : se placer à la racine du projet (là où se trouve libIDS.py), quel que soit l'endroit d'où on lance Jupyter ---
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

# %%
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import resample
from sklearn.metrics import f1_score
from libIDS import *
sns.set_theme(style="whitegrid")

train_brut = pd.read_csv(find_file("*training-set*.csv"))
test_brut = pd.read_csv(find_file("*testing-set*.csv"))

# %% [markdown]
# ## 1. Nettoyage
# Décision issue de l'étape 2 : on supprime `id`, les doublons exacts, et les lignes aux variables identiques mais au label
# contradictoire (Normal *et* Attaque pour les mêmes valeurs : l'information est inutilisable).

# %%
train = clean_data(train_brut)
test_officiel, test_strict = make_strict_test(test_brut, train)
bilan = pd.DataFrame({"lignes": [len(train_brut), len(train), len(test_officiel), len(test_strict)],
                      "% attaques": [100 * train_brut.label.mean(), 100 * train.label.mean(), 100 * test_officiel.label.mean(), 100 * test_strict.label.mean()]},
                     index=["train brut", "train nettoyé", "test officiel", "test strict"]).round(1)
bilan.to_csv("results/bilan_nettoyage.csv"); bilan

# %% [markdown]
# Le train nettoyé a ≈ 107 000 lignes et **51,8 % d'attaques** (au lieu de 68 %) : il est devenu **presque équilibré**, et plus proche du test.
# Le « test strict » retire en plus les flux du test déjà vus à l'entraînement : c'est une estimation plus honnête de la généralisation.

# %% [markdown]
# ## 2. Corrélations (TD2 §2.4)
# Corrélation de **Spearman** (sur les rangs) car les variables sont très asymétriques : Pearson serait faussé par les valeurs extrêmes.

# %%
X, y = split_xy(train)
X_num = X.drop(columns=CAT_FEATURES)
paires, a_retirer = analyze_correlations(X_num, bound=0.95, fig_name="figures/10_correlations.png")
print(f"{len(paires)} paires avec |rho| > 0.95 :"); [print("  ", p) for p in paires]
print("Variables retirées :", a_retirer)
json.dump(a_retirer, open("results/colonnes_retirees.json", "w"))

# %% [markdown]
# On retire, pour chaque paire très corrélée, la variable la plus redondante avec les autres. Ce choix **ne regarde pas la cible**
# (pas de fuite). On vérifiera dans `03_modeles` que ça ne dégrade pas la performance.

# %% [markdown]
# ## 3. Normalisation : est-ce vraiment utile ?
# On compare 3 traitements avec une régression logistique (validation croisée à 3 plis sur 40 000 lignes).

# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning
import warnings as w

idx = resample(np.arange(len(X)), n_samples=40000, stratify=y, random_state=SEED, replace=False)
Xs, ys = X.iloc[idx].reset_index(drop=True), y[idx]
num = [c for c in X_num.columns if c not in a_retirer]

def preproc(variante):
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=300, sparse_output=False)
    if variante == "aucune": return ColumnTransformer([("n", "passthrough", num), ("c", cat, CAT_FEATURES)])
    if variante == "standard seul": return ColumnTransformer([("n", StandardScaler(), num), ("c", cat, CAT_FEATURES)])
    return build_preprocessor(Xs, "linear", a_retirer)          # log(1+x) + standard

lignes = []
for v in ["aucune", "standard seul", "log + standard"]:
    f1, nonconv = [], 0
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xs, ys):
        pipe = Pipeline([("pre", preproc(v)), ("clf", LogisticRegression(max_iter=300))])
        with w.catch_warnings(record=True) as rec:
            w.simplefilter("always"); pipe.fit(Xs.iloc[tr], ys[tr])
            nonconv += any(issubclass(r.category, ConvergenceWarning) for r in rec)
        f1.append(f1_score(ys[va], pipe.predict(Xs.iloc[va])))
    lignes.append({"traitement": v, "F1 moyen": round(np.mean(f1), 4), "plis non convergés (sur 3)": nonconv})
norm = pd.DataFrame(lignes).set_index("traitement"); norm.to_csv("results/comparaison_normalisation.csv"); norm

# %% [markdown]
# Sans normalisation la régression logistique **ne converge pas** et performe mal ; la standardisation règle l'essentiel ;
# le `log(1+x)` apporte un petit gain en plus. On l'applique donc **uniquement** pour les modèles sensibles à l'échelle
# (régression logistique, SVM, MLP). Les arbres/forêts n'en ont pas besoin (invariants aux transformations monotones).

# %% [markdown]
# ## 4. Valeurs manquantes et encodage
# Aucun NaN, mais on garde un `SimpleImputer(median)` dans le pipeline par sécurité. Pour les catégories, on utilise un one-hot
# où les modalités rares (< 300 lignes) sont regroupées, et où une modalité **inconnue au moment du test** ne fait pas planter le modèle.

# %%
for c in CAT_FEATURES:
    inconnues = sorted(set(test_officiel[c]) - set(train[c]))
    rares = int((train[c].value_counts() < 300).sum())
    print(f"{c:8s}: {train[c].nunique():3d} modalités dans le train | {rares:3d} rares (<300 lignes) regroupées | inconnues du train dans le test : {inconnues}")
pre = build_preprocessor(X, "linear", a_retirer).fit(X)
print("Colonnes après encodage :", pre.transform(X.head(3)).shape[1], "(avant :", X.shape[1], ")")

# %% [markdown]
# ## 5. Rééquilibrage
# **Pas nécessaire en binaire** : après nettoyage on est à 52 % d'attaques / 48 % de normal (voir `results/bilan_nettoyage.csv`).
# Le problème multiclasse (10 types d'attaque, très déséquilibré) n'est **pas traité dans ce rendu** (voir README, « Ce qui reste à faire »).
