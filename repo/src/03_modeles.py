# %% [markdown]
# # 03 — Modèles : comparaison et réglage (classification binaire Normal / Attaque)
# Étape 4 du sujet, dans l'esprit des TD3 (SVM + GridSearchCV) et TD4 (MLP).
# **Démarche :** train nettoyé → split apprentissage/validation (stratifié) → on règle chaque modèle par `GridSearchCV`
# (validation croisée dans l'apprentissage) → on **choisit** le meilleur sur la validation → on le mesure sur le test.

# %%
# --- Démarrage : se placer à la racine du projet (là où se trouve libIDS.py), quel que soit l'endroit d'où on lance Jupyter ---
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

# %%
import warnings, json, time; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from libIDS import *

train = clean_data(pd.read_csv(find_file("*training-set*.csv")))
test_officiel, test_strict = make_strict_test(pd.read_csv(find_file("*testing-set*.csv")), train)
a_retirer = json.load(open("results/colonnes_retirees.json"))
X, y = split_xy(train)
X_tr, X_val, y_tr, y_val = split_data(X, y, val_size=0.2)       # TD3 §1.3
X_te, y_te = split_xy(test_officiel); X_st, y_st = split_xy(test_strict)
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

# %% [markdown]
# ## Les modèles comparés et pourquoi
# | Modèle | Pourquoi | Pré-traitement |
# |---|---|---|
# | Dummy (classe majoritaire) | plancher : si on ne le bat pas, le modèle ne sert à rien | – |
# | Régression logistique | base linéaire simple et interprétable | log + standardisation |
# | SVM **linéaire** | vu en TD3. Le noyau RBF est en O(n²) : impraticable sur 100 000 lignes | log + standardisation |
# | Random Forest | robuste, gère les relations non linéaires, peu de réglages | variables brutes |
# | MLP | vu en TD4 (réseau à couches cachées) | log + standardisation |

# %%
def pipe(mode, clf): return Pipeline([("pre", build_preprocessor(X_tr, mode, a_retirer)), ("clf", clf)])

recherches = {
  "Dummy":                (pipe("tree",   DummyClassifier(strategy="most_frequent")), {}),
  "Régression logistique":(pipe("linear", LogisticRegression(max_iter=500)),          {"clf__C": [0.1, 1, 10]}),
  "SVM linéaire":         (pipe("linear", LinearSVC(dual=False, max_iter=2000)),      {"clf__C": [0.01, 0.1, 1, 10]}),
  "Random Forest":        (pipe("tree",   RandomForestClassifier(n_estimators=100, random_state=SEED)),
                           {"clf__max_depth": [10, 20, None], "clf__min_samples_leaf": [1, 5]}),
  "MLP":                  (pipe("linear", MLPClassifier(early_stopping=True, max_iter=80, random_state=SEED)),
                           {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}),
}
modeles, meilleurs_params, temps = {}, {}, {}
for nom, (p, grille) in recherches.items():
    t0 = time.time()
    if grille:
        gs = GridSearchCV(p, grille, cv=cv, scoring="f1", n_jobs=1).fit(X_tr, y_tr)
        modeles[nom], meilleurs_params[nom] = gs.best_estimator_, {k.replace("clf__", ""): str(v) for k, v in gs.best_params_.items()}
    else:
        modeles[nom] = p.fit(X_tr, y_tr); meilleurs_params[nom] = {}
    temps[nom] = time.time() - t0
    print(f"{nom:22s} {temps[nom]:5.1f}s  {meilleurs_params[nom]}")
json.dump(meilleurs_params, open("results/meilleurs_hyperparametres.json", "w"), indent=1, ensure_ascii=False)

# %% [markdown]
# ## Résultats : validation (utilisée pour choisir) puis test (utilisé une seule fois, pour mesurer)

# %%
lignes = []
for nom, m in modeles.items():
    for jeu, (Xj, yj) in {"validation": (X_val, y_val), "test officiel": (X_te, y_te), "test strict": (X_st, y_st)}.items():
        lignes.append({"modèle": nom, "jeu": jeu, **evaluate_binary(m, Xj, yj)})
res = pd.DataFrame(lignes); res.round(4).to_csv("results/comparaison_modeles.csv", index=False)
for jeu in ["validation", "test officiel", "test strict"]:
    print(f"\n=== {jeu}"); print(res[res.jeu == jeu].drop(columns="jeu").set_index("modèle").round(3).to_string())

# %% [markdown]
# **Lecture :**
# - on lit d'abord la *validation* pour choisir ; le test sert à vérifier la généralisation ;
# - on regarde le **FPR** (fausses alarmes sur le trafic normal) en plus du F1, car un IDS qui crie au loup est inutilisable ;
# - la baisse de performance entre validation et test est discutée dans le rapport.

# %%
meilleur = res[res.jeu == "validation"].sort_values("F1", ascending=False).iloc[0]["modèle"]
print("Meilleur modèle sur la validation :", meilleur)
for nom, m in modeles.items(): joblib.dump(m, f"results/modele_{nom.replace(' ', '_')}.joblib")
json.dump({"meilleur": meilleur}, open("results/meilleur_modele.json", "w"))
pd.Series(temps, name="temps_recherche_s").round(1).to_csv("results/temps_recherche.csv")
