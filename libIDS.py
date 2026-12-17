# -*- coding: utf8 -*-
"""
libIDS.py : fonctions utiles du projet (même esprit que libANN.py du TD5).
Détection d'intrusions réseau sur UNSW-NB15 (classification binaire Normal / Attaque).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

SEED = 42
TARGET_BIN = "label"          # 0 = Normal, 1 = Attaque
TARGET_MULTI = "attack_cat"   # catégorie d'attaque
CAT_FEATURES = ["proto", "service", "state"]


# ---------------------------------------------------------------- chargement
def find_file(pattern):
    """Cherche un fichier en local, sur Kaggle (/kaggle/input) ou Colab (/content)."""
    for root in [Path("data"), Path("../data"), Path("/kaggle/input"), Path("/content"), Path(".")]:
        if root.exists():
            hits = sorted(root.rglob(pattern))
            if hits:
                return hits[0]
    raise FileNotFoundError(pattern)


def load_and_preview(file_path):
    """Charge un CSV, affiche dimensions, types et aperçu (comme TD2 §2.1)."""
    df = pd.read_csv(file_path)
    print("Dimensions :", df.shape)
    print(df.dtypes.value_counts().to_string())
    print(df.head(3).to_string())
    return df


# ---------------------------------------------------------------- qualité
def analyze_missing_values(df):
    """Compte les NaN et les valeurs infinies (TD2 §2.2)."""
    nb_nan = int(df.isna().sum().sum())
    nb_inf = int(np.isinf(df.select_dtypes("number")).sum().sum())
    print(f"Valeurs manquantes : {nb_nan} | valeurs infinies : {nb_inf}")
    return nb_nan, nb_inf


def analyze_class_balance(df, target_col):
    """Effectifs par classe et ratio majoritaire/minoritaire (TD2 §2.5)."""
    vc = df[target_col].value_counts()
    print(vc.to_string())
    print(f"Ratio majoritaire/minoritaire : {vc.max() / vc.min():.1f}")
    return vc


def analyze_duplicates(df):
    """Doublons exacts (hors id) et leur répartition par classe."""
    cols = [c for c in df.columns if c != "id"]
    dup = df.duplicated(subset=cols)
    print(f"Doublons exacts : {dup.sum()} ({dup.mean():.1%})")
    return dup


def clean_data(df):
    """Nettoyage retenu : on enlève id, les doublons exacts, puis les lignes dont les
    variables sont identiques mais dont le label Normal/Attaque est contradictoire."""
    df = df.drop(columns="id").drop_duplicates()
    feats = [c for c in df.columns if c not in (TARGET_BIN, TARGET_MULTI)]
    conflit = df.groupby(feats, sort=False)[TARGET_BIN].transform("nunique") > 1
    return df.loc[~conflit].reset_index(drop=True)


def make_strict_test(test, train_clean):
    """Test 'strict' : sans doublons et sans ligne déjà présente dans le train."""
    test = test.drop(columns="id").reset_index(drop=True)
    feats = [c for c in test.columns if c not in (TARGET_BIN, TARGET_MULTI)]
    h = lambda d: pd.util.hash_pandas_object(d[feats], index=False).values
    vus = set(h(train_clean))
    strict = test.drop_duplicates()
    return test, strict[[x not in vus for x in h(strict)]].reset_index(drop=True)


def split_xy(df):
    return df.drop(columns=[TARGET_BIN, TARGET_MULTI]), df[TARGET_BIN].values


# ---------------------------------------------------------------- corrélations
def analyze_correlations(X_num, bound=0.95, fig_name=None):
    """Matrice de Spearman + paires dont |rho| > bound (TD2 §2.4).
    Pour chaque paire, on retire la variable la plus redondante (corrélation moyenne la plus forte)."""
    corr = X_num.corr(method="spearman")
    if fig_name:
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                    xticklabels=True, yticklabels=True)
        plt.xticks(fontsize=6); plt.yticks(fontsize=6)
        plt.title("Corrélations de Spearman"); plt.savefig(fig_name, dpi=130, bbox_inches="tight"); plt.show()
    c = corr.abs()
    cols, a_retirer, paires = list(c.columns), [], []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if c.loc[a, b] > bound:
                paires.append((a, b, round(corr.loc[a, b], 3)))
                if a not in a_retirer and b not in a_retirer:
                    a_retirer.append(a if c[a].drop(a).mean() >= c[b].drop(b).mean() else b)
    return paires, a_retirer


# ---------------------------------------------------------------- prétraitement
def colonnes_asymetriques(X_num, seuil=1.0):
    """Variables positives dont |skewness| > seuil : candidates à log(1+x)."""
    s = X_num.skew()
    return [c for c in X_num.columns if X_num[c].min() >= 0 and abs(s[c]) > seuil]


def build_preprocessor(X_train, mode="linear", drop_cols=()):
    """mode='linear' : log(1+x) sur les variables asymétriques + StandardScaler + one-hot (SVM, MLP, régression log.)
       mode='tree'   : variables brutes + one-hot (forêts aléatoires)
    Tout est ajusté sur le train uniquement (on l'utilise dans un Pipeline)."""
    num = [c for c in X_train.columns if c not in CAT_FEATURES and c not in drop_cols]
    cat = [c for c in CAT_FEATURES if c not in drop_cols]
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=300, sparse_output=False)
    if mode == "tree":
        return ColumnTransformer([("num", SimpleImputer(strategy="median"), num), ("cat", ohe, cat)])
    log_cols = colonnes_asymetriques(X_train[num])
    autres = [c for c in num if c not in log_cols]
    pipe_log = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())])
    pipe_num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    return ColumnTransformer([("log", pipe_log, log_cols), ("num", pipe_num, autres), ("cat", ohe, cat)])


def split_data(X, y, val_size=0.2):
    """Sépare le train nettoyé en apprentissage / validation, stratifié sur y (TD3 §1.3).
    Le test officiel est fourni à part par les auteurs du dataset."""
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=val_size, stratify=y, random_state=SEED)
    print(f"apprentissage : {len(X_tr)} | validation : {len(X_val)}")
    print("proportion d'attaques ->", f"train {y_tr.mean():.3f} | val {y_val.mean():.3f}")
    return X_tr, X_val, y_tr, y_val


# ---------------------------------------------------------------- évaluation
def evaluate_binary(model, X, y, seuil=0.5):
    """Métriques d'un classifieur binaire. FPR = fausses alarmes sur le trafic normal."""
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)[:, 1]
        pred = (score >= seuil).astype(int)
    else:
        score = model.decision_function(X)
        pred = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "FPR": fp / (fp + tn), "ROC_AUC": roc_auc_score(y, score)}


def plot_confusion(model, X, y, title, fig_name=None):
    pred = model.predict(X)
    cm = confusion_matrix(y, pred)
    plt.figure(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Normal", "Attaque"], yticklabels=["Normal", "Attaque"])
    plt.xlabel("prédit"); plt.ylabel("réel"); plt.title(title)
    if fig_name: plt.savefig(fig_name, dpi=130, bbox_inches="tight")
    plt.show()
