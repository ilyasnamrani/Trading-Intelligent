"""
D05 - Module de Machine Learning et Deep Learning (Benchmark Complet)
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Objectif :
----------
Construire, optimiser (strictement sur Validation) et comparer l'ensemble
des familles de Machine Learning et Deep Learning pour predire la direction
du rendement de QQQ a t+1 :
  1. Baselines Communes :
     - Baseline Majoritaire (classe dominante du Train)
     - Reference SARIMAX(1,0,0) issue du Livrable D03
  2. Famille Lineaire & Noyaux :
     - Logistic Regression L2 (Ridge)
     - Logistic Regression L1 (Lasso)
     - Ridge Classifier
     - Linear SVC & SVC (noyau RBF)
  3. Famille Probabiliste & Voisins :
     - Gaussian Naive Bayes
     - K-Nearest Neighbors (KNN)
  4. Famille Arborescente & Ensembles :
     - Decision Tree (profondeur contrainte)
     - Random Forest Classifier
     - Extra Trees Classifier
     - AdaBoost Classifier
     - HistGradientBoosting Classifier
  5. Famille Deep Learning (PyTorch - module dl_models.py) :
     - PyTorch LSTM (Long Short-Term Memory)
     - PyTorch GRU (Gated Recurrent Unit)
     - PyTorch 1D-CNN (Convolution temporelle)
     - PyTorch MLP (Perceptron multicouche)

Protocole d'etancheite :
-----------------------
  - Train (2018-2022)      : Estimation des poids et StandardScaler
  - Validation (2023-2024) : Tuning des hyperparametres & SELECTION DU CHAMPION
  - Test Gele (2025-2026)  : Evaluation finale aveugle (jamais utilise pour choisir)
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    AdaBoostClassifier, HistGradientBoostingClassifier
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

# Permettre l'import de dl_models quel que soit le repertoire de lancement
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dl_models import run_dl_benchmark

warnings.filterwarnings("ignore")

# ─── CONFIGURATION & CHEMINS ────────────────────────────────────────────────
PROCESSED_DATA_PATH = os.path.join("data", "processed", "features.csv")
GARCH_DATA_PATH     = os.path.join("data", "processed", "garch_volatility.csv")
FIGURES_DIR         = os.path.join("reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

DATE_TRAIN_END = "2022-12-31"
DATE_VAL_END   = "2024-12-31"
SEED = 42


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT ET INGENIERIE DES FEATURES D05
# ═══════════════════════════════════════════════════════════════════════════════

def compute_rsi(prices, window=14):
    """Calcule le Relative Strength Index (RSI) sur 14 seances."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_macd(prices, fast=12, slow=26, signal=9):
    """Calcule le MACD et son histogramme."""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def build_ml_dataset():
    """
    Construit la matrice de features X_t (11 variables connues a la cloture t)
    et la variable cible binaire target_direction = 1 si r_{t+1} > 0.
    Chaque modele recoit simultanement le vecteur complet X_t = [x1, ..., x11].
    """
    if not os.path.exists(PROCESSED_DATA_PATH):
        raise FileNotFoundError(f"Fichier {PROCESSED_DATA_PATH} introuvable. Executez src/data.py.")

    df = pd.read_csv(PROCESSED_DATA_PATH, index_col=0, parse_dates=True)

    df["r_qqq_lag2"] = df["r_qqq"].shift(2)
    df["r_qqq_lag3"] = df["r_qqq"].shift(3)
    df["r_spy_lag2"] = df["r_spy"].shift(2)

    df["rsi_14"] = compute_rsi(df["close_qqq"], window=14)
    df["sma_20"] = df["close_qqq"].rolling(20).mean()
    df["sma_ratio"] = df["close_qqq"] / df["sma_20"] - 1.0

    _, _, macd_h = compute_macd(df["close_qqq"])
    df["macd_diff"] = macd_h

    if os.path.exists(GARCH_DATA_PATH):
        garch_df = pd.read_csv(GARCH_DATA_PATH, index_col=0, parse_dates=True)
        df["garch_vol"] = garch_df["sigma_pred"].reindex(df.index).fillna(df["vol_20"])
    else:
        df["garch_vol"] = df["vol_20"]

    df["target_direction"] = (df["target"] > 0).astype(int)

    feature_cols = [
        "r_qqq", "r_qqq_lag1", "r_qqq_lag2", "r_qqq_lag5",
        "r_spy", "r_spy_lag1",
        "vol_20", "garch_vol",
        "rsi_14", "sma_ratio", "macd_diff",
    ]
    clean_df = df.dropna(subset=feature_cols + ["target_direction", "target"]).copy()
    return clean_df, feature_cols


# ═══════════════════════════════════════════════════════════════════════════════
# 2. DECOUPAGE TEMPOREL ET STANDARDISATION ETANCHE
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_splits(df, feature_cols):
    """Decoupe Train / Val / Test et ajuste StandardScaler UNIQUEMENT sur Train."""
    train_mask = df.index <= DATE_TRAIN_END
    val_mask   = (df.index > DATE_TRAIN_END) & (df.index <= DATE_VAL_END)
    test_mask  = df.index > DATE_VAL_END

    X = df[feature_cols]
    y = df["target_direction"]
    r_target = df["target"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[train_mask])
    X_val_scaled   = scaler.transform(X[val_mask])
    X_test_scaled  = scaler.transform(X[test_mask])

    return {
        "X_train": X_train_scaled, "y_train": y[train_mask].values, "r_train": r_target[train_mask].values, "idx_train": X[train_mask].index,
        "X_val":   X_val_scaled,   "y_val":   y[val_mask].values,   "r_val":   r_target[val_mask].values,   "idx_val":   X[val_mask].index,
        "X_test":  X_test_scaled,  "y_test":  y[test_mask].values,  "r_test":  r_target[test_mask].values,  "idx_test":  X[test_mask].index,
        "scaler": scaler, "raw_X": X
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TUNING STRICT SUR VALIDATION & CATALOGUE COMPLET DES MODELES ML
# ═══════════════════════════════════════════════════════════════════════════════

def tune_on_validation(candidates, X_tr, y_tr, X_v, y_v):
    """Selectionne le meilleur hyperparametre UNIQUEMENT selon l'Accuracy Validation."""
    best_model, best_score = None, -1.0
    for model in candidates:
        model.fit(X_tr, y_tr)
        score = accuracy_score(y_v, model.predict(X_v))
        if score > best_score:
            best_score = score
            best_model = model
    return best_model


def get_tuned_ml_models(splits):
    """
    Construit et calibre sur Validation l'ensemble des familles ML :
      - Lineaires & Noyaux (Logistic L2, Logistic L1, Ridge, LinearSVC, SVC RBF)
      - Probabiliste & Voisins (GaussianNB, KNN)
      - Arbres & Ensembles (DecisionTree, RandomForest, ExtraTrees, AdaBoost, HistGradientBoosting)
    """
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_v,  y_v  = splits["X_val"],   splits["y_val"]

    models = {
        # ── Famille Lineaire ──
        "Logistic_L2_Ridge": (
            "Linéaire",
            tune_on_validation([
                LogisticRegression(penalty="l2", C=c, solver="lbfgs", random_state=SEED, max_iter=500)
                for c in [0.01, 0.1, 1.0, 10.0]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "Logistic_L1_Lasso": (
            "Linéaire",
            tune_on_validation([
                LogisticRegression(penalty="l1", C=c, solver="liblinear", random_state=SEED, max_iter=500)
                for c in [0.05, 0.1, 0.5, 1.0]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "Ridge_Classifier": (
            "Linéaire",
            tune_on_validation([
                CalibratedClassifierCV(RidgeClassifier(alpha=a, random_state=SEED), cv=3)
                for a in [1.0, 10.0, 50.0, 100.0]
            ], X_tr, y_tr, X_v, y_v)
        ),

        # ── Famille SVM / Noyaux ──
        "Linear_SVC": (
            "SVM / Noyau",
            tune_on_validation([
                CalibratedClassifierCV(LinearSVC(C=c, random_state=SEED, max_iter=2000), cv=3)
                for c in [0.01, 0.1, 1.0]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "SVC_RBF": (
            "SVM / Noyau",
            tune_on_validation([
                SVC(C=c, kernel="rbf", probability=True, random_state=SEED)
                for c in [0.1, 0.5, 1.0, 2.0]
            ], X_tr, y_tr, X_v, y_v)
        ),

        # ── Famille Probabiliste & Voisins ──
        "Gaussian_NB": (
            "Probabiliste",
            GaussianNB().fit(X_tr, y_tr)
        ),
        "KNN_Classifier": (
            "Voisins",
            tune_on_validation([
                KNeighborsClassifier(n_neighbors=k)
                for k in [5, 11, 21, 35]
            ], X_tr, y_tr, X_v, y_v)
        ),

        # ── Famille Arbres & Ensembles ──
        "Decision_Tree": (
            "Arbre",
            tune_on_validation([
                DecisionTreeClassifier(max_depth=d, min_samples_leaf=15, random_state=SEED)
                for d in [2, 3, 4, 5]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "Random_Forest": (
            "Ensemble (Bagging)",
            tune_on_validation([
                RandomForestClassifier(n_estimators=150, max_depth=d, min_samples_split=10,
                                       max_features="sqrt", random_state=SEED, n_jobs=-1)
                for d in [3, 4, 6]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "Extra_Trees": (
            "Ensemble (Bagging)",
            tune_on_validation([
                ExtraTreesClassifier(n_estimators=150, max_depth=d, min_samples_split=10,
                                     random_state=SEED, n_jobs=-1)
                for d in [3, 4, 6]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "AdaBoost": (
            "Ensemble (Boosting)",
            tune_on_validation([
                AdaBoostClassifier(n_estimators=n, learning_rate=0.05, random_state=SEED)
                for n in [50, 100, 150]
            ], X_tr, y_tr, X_v, y_v)
        ),
        "Hist_Gradient_Boosting": (
            "Ensemble (Boosting)",
            tune_on_validation([
                HistGradientBoostingClassifier(max_iter=100, max_depth=d, learning_rate=0.03,
                                               l2_regularization=1.0, random_state=SEED)
                for d in [2, 3, 4]
            ], X_tr, y_tr, X_v, y_v)
        ),
    }
    return models


# ═══════════════════════════════════════════════════════════════════════════════
# 4. EVALUATION & BENCHMARK UNIFIE (ML + PYTORCH DL + BASELINES)
# ═══════════════════════════════════════════════════════════════════════════════

def score_predictions(y_true, y_pred, y_prob, name, family, fit_time, pred_time_ms):
    acc  = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec  = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1   = f1_score(y_true, y_pred, average="macro") * 100.0
    try:
        auc = roc_auc_score(y_true, y_prob) * 100.0
    except Exception:
        auc = 50.0
    return {
        "Modele": name,
        "Famille": family,
        "Accuracy_%": acc,
        "Hit_Ratio_%": acc,
        "Precision_%": prec,
        "Recall_%": rec,
        "Macro_F1_%": f1,
        "ROC_AUC_%": auc,
        "Fit_Time_s": fit_time,
        "Pred_Time_ms": pred_time_ms,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def run_benchmark(splits):
    """Evalue Baselines + Tous les modeles ML + Tous les modeles PyTorch DL."""
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_v,  y_v  = splits["X_val"],   splits["y_val"]
    X_te, y_te = splits["X_test"],  splits["y_test"]

    # 1. Baseline Majoritaire (classe dominante sur Train)
    maj_class = int(y_tr.mean() >= 0.5)
    base_v  = score_predictions(y_v,  np.full_like(y_v, maj_class),  np.full_like(y_v, 0.5, dtype=float),
                                "Baseline_Majoritaire", "Baseline", 0.001, 0.001)
    base_te = score_predictions(y_te, np.full_like(y_te, maj_class), np.full_like(y_te, 0.5, dtype=float),
                                "Baseline_Majoritaire", "Baseline", 0.001, 0.001)

    val_metrics  = [base_v]
    test_metrics = [base_te]
    eval_cache   = {}

    # 2. Tous les modeles ML (calibres sur Validation)
    ml_models = get_tuned_ml_models(splits)
    for name, (family, model) in ml_models.items():
        t0 = time.time()
        model.fit(X_tr, y_tr)
        fit_t = time.time() - t0

        t1 = time.time()
        yp_v = model.predict(X_v)
        pt_v = (time.time() - t1) / len(X_v) * 1000.0
        pr_v = model.predict_proba(X_v)[:, 1] if hasattr(model, "predict_proba") else yp_v.astype(float)

        t2 = time.time()
        yp_te = model.predict(X_te)
        pt_te = (time.time() - t2) / len(X_te) * 1000.0
        pr_te = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else yp_te.astype(float)

        rv = score_predictions(y_v,  yp_v,  pr_v,  name, family, fit_t, pt_v)
        rt = score_predictions(y_te, yp_te, pr_te, name, family, fit_t, pt_te)
        val_metrics.append(rv)
        test_metrics.append(rt)
        eval_cache[name] = {"val": rv, "test": rt, "model": model}

    # 3. Modeles Deep Learning (PyTorch : LSTM, GRU, 1D-CNN, MLP)
    dl_val, dl_test, dl_cache = run_dl_benchmark(splits, window=10)
    val_metrics.extend(dl_val)
    test_metrics.extend(dl_test)
    eval_cache.update(dl_cache)

    df_val  = pd.DataFrame(val_metrics).drop(columns=["y_pred", "y_prob"]).sort_values("Accuracy_%", ascending=False).reset_index(drop=True)
    df_test = pd.DataFrame(test_metrics).drop(columns=["y_pred", "y_prob"]).sort_values("Accuracy_%", ascending=False).reset_index(drop=True)

    return df_val, df_test, eval_cache


# ═══════════════════════════════════════════════════════════════════════════════
# 5. VISUALISATION D'AUDIT D05 (4 PANNEAUX)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_d05_results(df_val, df_test, eval_cache, feature_names, splits):
    """Genere la figure consolidee a 4 panneaux pour le Livrable D05."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle(
        "D05 — Benchmark Complet ML (12 modeles) & Deep Learning PyTorch (4 modeles)\n"
        "Selection stricte sur Validation (2023-2024) | Variante B01 · QQQ",
        fontsize=13, fontweight="bold"
    )
    plt.style.use("seaborn-v0_8-darkgrid")

    # ── Panneau 1 : Comparatif Hit Ratio (Validation vs Test) ──
    ax = axes[0, 0]
    merged = df_val[["Modele", "Accuracy_%"]].merge(
        df_test[["Modele", "Accuracy_%"]], on="Modele", suffixes=("_Val", "_Test")
    )
    x = np.arange(len(merged))
    w = 0.38
    ax.bar(x - w/2, merged["Accuracy_%_Val"],  w, label="Validation (2023-2024)", color="#1f77b4", alpha=0.85)
    ax.bar(x + w/2, merged["Accuracy_%_Test"], w, label="Test Gele (2025-2026)",  color="#2ca02c", alpha=0.85)
    ax.axhline(50.0,  color="red",     ls="--", lw=1.2, label="Hasard (50%)")
    ax.axhline(52.78, color="#ff7f0e", ls=":",  lw=1.5, label="SARIMAX Val (52.78%)")
    ax.set_title("1. Hit Ratio (%) — Tous les modeles ML & PyTorch DL")
    ax.set_ylabel("Accuracy / Hit Ratio (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ") for m in merged["Modele"]], rotation=38, ha="right", fontsize=8)
    ax.set_ylim(42, 60)
    ax.legend(fontsize=8, loc="upper right")

    # ── Panneau 2 : Importance des Features (Random Forest) ──
    ax = axes[0, 1]
    rf_model = eval_cache["Random_Forest"]["model"]
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)
    ax.barh(range(len(idx)), importances[idx], color="#9467bd", alpha=0.85)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx], fontsize=9)
    ax.set_title("2. Importance des 11 Variables (Vecteur X_t — Random Forest)")
    ax.set_xlabel("Importance Relative (Gini MDI)")

    # ── Panneau 3 : Courbes ROC sur Test Gele (representants par famille) ──
    ax = axes[1, 0]
    y_test = splits["y_test"]
    val_only = df_val[df_val["Modele"] != "Baseline_Majoritaire"]
    champion_name = val_only.iloc[0]["Modele"]

    rep_models = list(dict.fromkeys([
        champion_name, "Logistic_L2_Ridge", "Random_Forest", "PyTorch_LSTM", "PyTorch_CNN_1D"
    ]))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    for name, color in zip(rep_models, colors):
        if name in eval_cache:
            yp = eval_cache[name]["test"]["y_prob"]
            fpr, tpr, _ = roc_curve(y_test, yp)
            auc = roc_auc_score(y_test, yp) * 100.0
            ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{name.replace('_', ' ')} (AUC={auc:.1f}%)")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="Aleatoire (50%)")
    ax.set_title("3. Courbes ROC sur Test Gele (Par famille ML & DL)")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend(fontsize=8, loc="lower right")

    # ── Panneau 4 : Matrice de Confusion du Champion (choisi sur Validation) ──
    ax = axes[1, 1]
    champ_pred = eval_cache[champion_name]["test"]["y_pred"]
    cm = confusion_matrix(y_test, champ_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Baisse (0)", "Hausse (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"4. Matrice Test du Champion Validation : {champion_name.replace('_', ' ')}")
    ax.grid(False)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "D05_ml_dl_comparatif.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path, champion_name


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PIPELINE D05 COMPLET
# ═══════════════════════════════════════════════════════════════════════════════

def run_d05_pipeline():
    """Execute le benchmark complet ML + PyTorch DL du Livrable D05."""
    print("=" * 72)
    print("  LIVRABLE D05 - BENCHMARK COMPLET ML (12) & DEEP LEARNING PYTORCH (4)")
    print("=" * 72)

    df, feature_cols = build_ml_dataset()
    splits = prepare_splits(df, feature_cols)

    print(f"[1/4] Dataset ML/DL construit : {len(df)} seances x {len(feature_cols)} features.")
    print(f"      Train (2018-2022) : {len(splits['X_train'])} | Val (2023-2024) : {len(splits['X_val'])} | Test (2025-2026) : {len(splits['X_test'])}")

    print(f"\n[2/4] Entrainement & tuning sur Validation (Seed={SEED})...")
    df_val, df_test, eval_cache = run_benchmark(splits)

    print("\n" + "─" * 72)
    print("  CLASSEMENT VALIDATION (2023-2024) — BASE DE SELECTION DU CHAMPION")
    print("─" * 72)
    print(df_val.to_string(index=False))

    print("\n" + "─" * 72)
    print("  EVALUATION HORS-ECHANTILLON SUR TEST GELE (2025-2026)")
    print("─" * 72)
    print(df_test.to_string(index=False))

    print(f"\n[3/4] Generation du graphique d'audit D05...")
    fig_path, champion_name = plot_d05_results(df_val, df_test, eval_cache, feature_cols, splits)
    print(f"      Graphique genere : {fig_path}")
    print(f"      >>> CHAMPION OFFICIEL (Validation) : {champion_name}")

    print(f"\n[4/4] Sauvegarde des predictions (Val + Test) pour le Livrable D06...")
    val_export = pd.DataFrame(index=splits["idx_val"])
    val_export["split"] = "val"
    val_export["r_actual"] = splits["r_val"]
    val_export["target_direction"] = splits["y_val"]
    for name in eval_cache.keys():
        val_export[f"pred_{name}"] = eval_cache[name]["val"]["y_pred"]
        val_export[f"prob_{name}"] = eval_cache[name]["val"]["y_prob"]

    test_export = pd.DataFrame(index=splits["idx_test"])
    test_export["split"] = "test"
    test_export["r_actual"] = splits["r_test"]
    test_export["target_direction"] = splits["y_test"]
    for name in eval_cache.keys():
        test_export[f"pred_{name}"] = eval_cache[name]["test"]["y_pred"]
        test_export[f"prob_{name}"] = eval_cache[name]["test"]["y_prob"]

    pred_export = pd.concat([val_export, test_export])
    out_preds = os.path.join("data", "processed", "ml_predictions.csv")
    pred_export.to_csv(out_preds)
    print(f"      Fichier sauvegarde : {out_preds} ({len(pred_export)} seances : Val + Test)")

    print(f"\n{'='*72}")
    print("  D05 TERMINE — Benchmark ML + PyTorch DL pret pour D06.")
    print(f"{'='*72}")

    return {
        "df_val": df_val,
        "df_test": df_test,
        "champion_name": champion_name,
        "fig_path": fig_path,
        "eval_cache": eval_cache,
        "feature_cols": feature_cols,
    }


if __name__ == "__main__":
    run_d05_pipeline()
