# %% [markdown]
# # 01 — Compréhension des données (UNSW-NB15)
# Étape 1 (problème) et étape 2 (données) du sujet. On ne fait ici que de l'**univarié** et du **bivarié**.
# Les fonctions sont dans `libIDS.py`.

# %%
# --- Démarrage : se placer à la racine du projet (là où se trouve libIDS.py), quel que soit l'endroit d'où on lance Jupyter ---
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

# %%
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from libIDS import *
sns.set_theme(style="whitegrid")

# %% [markdown]
# ## 1. Chargement
# On charge les deux fichiers officiels : un train et un test, fournis par les auteurs du dataset.

# %%
train = load_and_preview(find_file("*training-set*.csv"))
test = pd.read_csv(find_file("*testing-set*.csv"))
print("Test :", test.shape)

# %% [markdown]
# **Ce qu'on voit :** 45 colonnes = `id` (inutile), 2 cibles (`label` binaire, `attack_cat` multiclasse), 3 variables catégorielles
# (`proto`, `service`, `state`) et 39 numériques.

# %% [markdown]
# ## 2. Valeurs manquantes (TD2 §2.2)

# %%
analyze_missing_values(train); analyze_missing_values(test)
print(train["service"].value_counts().head(5).to_string())

# %% [markdown]
# Pas de NaN. Le `'-'` dans `service` signifie « service non identifié » : c'est une **information**, pas un trou à boucher.

# %% [markdown]
# ## 3. Variable cible : équilibre des classes (TD2 §2.5)

# %%
print("--- label (binaire), train"); vb = analyze_class_balance(train, TARGET_BIN)
print("\n--- attack_cat (multiclasse), train"); vm = analyze_class_balance(train, TARGET_MULTI)
print(f"\nPart d'attaques : train {train[TARGET_BIN].mean():.1%} | test {test[TARGET_BIN].mean():.1%}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(y=train[TARGET_MULTI], order=vm.index, ax=ax[0], color="#3b6ea5"); ax[0].set_title("Train : attack_cat")
sns.countplot(y=test[TARGET_MULTI], order=vm.index, ax=ax[1], color="#e08e45"); ax[1].set_title("Test : attack_cat")
plt.tight_layout(); plt.savefig("figures/01_classes.png", dpi=130); plt.show()

# %% [markdown]
# Deux constats : (1) en multiclasse le déséquilibre est énorme (Worms : 130 exemples contre 56 000 pour Normal) ;
# (2) le train a 68 % d'attaques mais le test seulement 55 % : **les deux jeux n'ont pas la même composition**.

# %% [markdown]
# ## 4. Doublons (non demandé explicitement dans les TD, mais indispensable)

# %%
dup = analyze_duplicates(train)
tab = pd.DataFrame({"total": train[TARGET_MULTI].value_counts(), "doublons": train.loc[dup, TARGET_MULTI].value_counts()}).fillna(0)
tab["% doublons"] = (100 * tab.doublons / tab.total).round(1); tab.sort_values("% doublons", ascending=False)

# %% [markdown]
# **Découverte importante :** 38,6 % du train est en doublon, surtout `Generic` (89 %) et `DoS` (69 %). Si on laisse ces doublons,
# une même ligne peut se retrouver à la fois dans l'apprentissage et dans la validation → les scores sont **gonflés**
# (on le mesurera dans `03_modeles`). On les supprime donc.

# %% [markdown]
# ## 5. Analyse univariée des variables numériques (TD2 §2.3)

# %%
num_cols = [c for c in train.columns if c not in ["id", TARGET_BIN, TARGET_MULTI] + CAT_FEATURES]
asym = train[num_cols].skew().sort_values(ascending=False)
print(f"{(asym.abs() > 2).sum()} variables sur {len(num_cols)} ont |skewness| > 2")
print(asym.head(6).round(1).to_string())

fig, axes = plt.subplots(2, 4, figsize=(15, 5))
for j, c in enumerate(["dur", "sbytes", "rate", "sload"]):
    axes[0, j].hist(train[c], bins=50, color="#3b6ea5"); axes[0, j].set_title(c)
    axes[1, j].hist(np.log1p(train[c]), bins=50, color="#e08e45"); axes[1, j].set_title(f"log(1+{c})")
plt.tight_layout(); plt.savefig("figures/02_distributions_log.png", dpi=130); plt.show()

# %% [markdown]
# Beaucoup de variables (volumes, débits, durées) ont une **queue très lourde** : quelques flux énormes écrasent le reste.
# Le passage au `log(1+x)` rend la distribution beaucoup plus régulière → on s'en servira pour les modèles sensibles à l'échelle.

# %% [markdown]
# ## 6. Analyse bivariée : quelles variables sont liées à la cible ? (TD2 §2.6)
# Les distributions sont très asymétriques : on utilise un test **non paramétrique** (Mann-Whitney). Avec 175 000 lignes
# les p-values sont toujours minuscules ; on regarde donc la **taille d'effet** `r = 2·AUC − 1` (0 = aucun lien).

# %%
y = train[TARGET_BIN]; lignes = []
for c in num_cols:
    u, p = stats.mannwhitneyu(train.loc[y == 1, c], train.loc[y == 0, c])
    lignes.append((c, 2 * u / ((y == 1).sum() * (y == 0).sum()) - 1))
effet = pd.DataFrame(lignes, columns=["variable", "r"]).set_index("variable")
effet = effet.reindex(effet.r.abs().sort_values(ascending=False).index)
print(effet.head(8).round(2).to_string())

plt.figure(figsize=(7, 6)); t = effet.head(20).iloc[::-1]
plt.barh(t.index, t.r, color=["#c0504d" if v > 0 else "#4c9a6a" for v in t.r]); plt.axvline(0, color="k", lw=.8)
plt.title("Variables les plus liées à label (r de Mann-Whitney)"); plt.savefig("figures/03_effet_label.png", dpi=130, bbox_inches="tight"); plt.show()

# %% [markdown]
# `sttl` (durée de vie IP côté source) et `ct_state_ttl` sont les plus liées à la cible. Pour les variables catégorielles :

# %%
def cramers_v(a, b):
    ct = pd.crosstab(a, b); chi2 = stats.chi2_contingency(ct)[0]
    return np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
for c in CAT_FEATURES: print(f"V de Cramér ({c} ~ label) = {cramers_v(train[c], train[TARGET_BIN]):.2f}")
print("\nModalités de 'proto' dans le test absentes du train :", len(set(test.proto) - set(train.proto)))

# %% [markdown]
# ## 7. Bilan → décisions pour l'étape suivante
# | Constat | Décision |
# |---|---|
# | `id` sans information | supprimée |
# | 38,6 % de doublons, labels contradictoires | nettoyage avant tout split |
# | Variables très asymétriques | `log(1+x)` + standardisation (modèles sensibles à l'échelle) |
# | `proto` : 133 modalités, certaines absentes du train | one-hot avec modalités rares/inconnues regroupées |
# | Train 68 % d'attaques, test 55 % | deux jeux de test + prudence sur l'interprétation |
