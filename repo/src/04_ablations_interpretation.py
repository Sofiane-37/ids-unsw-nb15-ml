# %% [markdown]
# # 04 — Vérifier nos choix (ablations) et interpréter
# On ne suppose pas que chaque choix de pré-traitement est bon : on le **teste en le retirant**.

# %%
# --- Démarrage : se placer à la racine du projet (là où se trouve libIDS.py), quel que soit l'endroit d'où on lance Jupyter ---
import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

# %%
import warnings, json; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib, matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve
from libIDS import *
sns.set_theme(style="whitegrid")

train_brut = pd.read_csv(find_file("*training-set*.csv"))
train = clean_data(train_brut)
test_officiel, test_strict = make_strict_test(pd.read_csv(find_file("*testing-set*.csv")), train)
a_retirer = json.load(open("results/colonnes_retirees.json"))
X, y = split_xy(train); X_tr, X_val, y_tr, y_val = split_data(X, y, val_size=0.2)
X_te, y_te = split_xy(test_officiel)
rf_params = dict(n_estimators=100, max_depth=20, min_samples_leaf=1, random_state=SEED)   # meilleurs paramètres trouvés en 03

# %% [markdown]
# ## Ablation 1 — le nettoyage des doublons change-t-il les scores ?
# Validation croisée 3 plis avec la même forêt, sur le train **brut** puis sur le train **nettoyé**.

# %%
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
def cv_f1(df, drop=()):
    Xd, yd = split_xy(df.drop(columns="id") if "id" in df.columns else df)
    p = Pipeline([("pre", build_preprocessor(Xd, "tree", drop)), ("clf", RandomForestClassifier(**rf_params))])
    return cross_val_score(p, Xd, yd, cv=cv, scoring="f1")
f_brut, f_net = cv_f1(train_brut, a_retirer), cv_f1(train, a_retirer)
abl1 = pd.DataFrame({"F1 (moyenne 3 plis)": [f_brut.mean(), f_net.mean()], "écart-type": [f_brut.std(), f_net.std()]},
                    index=["train BRUT (avec doublons)", "train NETTOYÉ"]).round(4)
abl1.to_csv("results/ablation_doublons.csv"); abl1

# %% [markdown]
# Le score est **plus élevé avec les doublons** : ce n'est pas un meilleur modèle, c'est de la **fuite** (une même ligne en apprentissage
# et en validation). Le nettoyage donne la performance honnête.

# %% [markdown]
# ## Ablation 2 — retirer les variables corrélées coûte-t-il quelque chose ?

# %%
lignes = []
for nom, drop in [("toutes les variables", ()), (f"sans les {len(a_retirer)} variables corrélées", tuple(a_retirer))]:
    p = Pipeline([("pre", build_preprocessor(X_tr, "tree", drop)), ("clf", RandomForestClassifier(**rf_params))]).fit(X_tr, y_tr)
    for jeu, (Xj, yj) in {"validation": (X_val, y_val), "test officiel": (X_te, y_te)}.items():
        lignes.append({"variante": nom, "jeu": jeu, **{k: round(v, 4) for k, v in evaluate_binary(p, Xj, yj).items() if k in ("F1", "FPR", "ROC_AUC")}})
abl2 = pd.DataFrame(lignes); abl2.to_csv("results/ablation_correlees.csv", index=False); abl2

# %% [markdown]
# Les performances sont quasi identiques : retirer ces variables simplifie le modèle sans le dégrader. C'est la justification du choix
# (le gain est la simplicité, pas le score).

# %% [markdown]
# ## Interprétation du meilleur modèle (Random Forest)

# %%
rf = joblib.load("results/modele_Random_Forest.joblib")
plot_confusion(rf, X_te, y_te, "Random Forest — test officiel", "figures/20_confusion_test.png")

# %%
plt.figure(figsize=(6, 5))
for nom in ["Régression logistique", "SVM linéaire", "Random Forest", "MLP"]:
    m = joblib.load(f"results/modele_{nom.replace(' ', '_')}.joblib")
    s = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_te)
    f, t, _ = roc_curve(y_te, s); plt.plot(f, t, label=nom)
plt.plot([0, 1], [0, 1], "k--", lw=.7); plt.xlabel("taux de faux positifs"); plt.ylabel("rappel"); plt.legend()
plt.title("Courbes ROC — test officiel"); plt.savefig("figures/21_roc_test.png", dpi=130, bbox_inches="tight"); plt.show()

# %%
noms = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=[n.split("__")[-1] for n in noms]).sort_values(ascending=False)
imp.head(10).round(3).to_csv("results/importance_rf.csv")
plt.figure(figsize=(6, 4)); imp.head(10).iloc[::-1].plot.barh(color="#3b6ea5")
plt.title("Importance des variables (Random Forest)"); plt.savefig("figures/22_importance_rf.png", dpi=130, bbox_inches="tight"); plt.show()
imp.head(8).round(3)

# %% [markdown]
# `sttl` domine. L'importance de Gini est **biaisée** quand des variables sont corrélées entre elles (elles se partagent l'importance) :
# à lire comme un ordre de grandeur, pas comme une vérité.

# %% [markdown]
# ## Pourquoi tant de fausses alarmes sur le test ? (observation)
# En validation le FPR est ≈ 8 %, sur le test ≈ 27 %. Regardons la variable la plus importante, `sttl`.

# %%
p_te = rf.predict_proba(X_te)[:, 1]; fp = (p_te >= .5) & (y_te == 0)
N_tr, N_te = train[train.label == 0], test_officiel[test_officiel.label == 0]
obs = pd.DataFrame({"Normal train": N_tr.sttl.value_counts(normalize=True), "Normal test": N_te.sttl.value_counts(normalize=True)}).loc[[31, 62, 254]].round(3)
obs["FPR du modèle (Normal test)"] = [round(float(fp[(y_te == 0) & (test_officiel.sttl.values == v)].sum() / max(1, ((y_te == 0) & (test_officiel.sttl.values == v)).sum())), 3) for v in [31, 62, 254]]
print(f"Part des faux positifs avec sttl = 254 : {(test_officiel.sttl.values[fp] == 254).mean():.1%}")
obs.to_csv("results/observation_sttl.csv"); obs

# %% [markdown]
# Dans le train, le trafic **normal** a presque toujours `sttl = 31` ; dans le test, une grande part du trafic normal a `sttl = 254`
# (valeur typique des attaques dans le train), et c'est là que se concentrent les fausses alarmes. **Hypothèse (non démontrée ici)** :
# le test contient des flux normaux d'un type peu présent à l'entraînement (décalage de distribution). On ne conclut pas plus loin dans ce rendu.
