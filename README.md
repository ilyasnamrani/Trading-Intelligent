# QUANT LAB — Trading Intelligent (B01 · QQQ)

> **Projet :** Trading Intelligent — De la donnée de marché à une application de trading quantitatif  
> **Responsable pédagogique :** Pr. Tawfik Masrour | Département d'informatique — FS Rabat  
> **Actif étudié :** **QQQ** (Invesco QQQ Trust / Nasdaq-100) | **Benchmark :** **SPY** (S&P 500)  
> **Binôme :** Amrani Ilyas & Atattou Youssef  

---

###  Documents de Référence & Navigation des Livrables

* 📄 **Document Fondateur :** [Consulter le Cahier des Charges Intégral du Projet](reports/cahier_des_charges.md)

| Livrable | Statut | Accès au document complet |
| :--- | :---: | :--- |
| **D01 — Cadrage & Architecture** | Validé | [Consulter le rapport D01](reports/D01_cadrage.md) |
| **D02 — Données, Ingestion & Audit** | Validé | [Consulter le rapport D02](reports/D02_rapport.md) |
| **D03 — Économétrie de la moyenne** | Validé | [Consulter le rapport D03](reports/D03_rapport.md) |
| **D04 — Module de Risque (GARCH)** | Validé | [Consulter le rapport D04](reports/D04_risque.md) |
| **D05 — Machine Learning & Deep Learning** | **Actuel (ci-dessous)** | *Affiché sur cette page* |
| **D06 — Stratégie & Backtesting** |  À venir | `reports/D06_backtest.md` |
| **D07 — Application Web (Streamlit)** |  À venir | Code `app.py` |
| **D08 — Paper Trading (5 séances)** |  À venir | `reports/D08_paper_trading.md` |
| **D09 — Reproductibilité & Tests** |  À venir | `tests/` & `pytest` |
| **D10 — Rapport Final & Soutenance** |  À venir | `reports/final_report.pdf` |

---

# Livrable Actuel : D05 — Machine Learning (12 Modèles) & Deep Learning PyTorch (4 Modèles)

## 1. Objectif et Critères d'Acceptation

Le livrable D05 évalue si des approches non-linéaires de **Machine Learning** et de **Deep Learning temporel (PyTorch)** surpassent nos références communes pour prédire la direction du rendement de QQQ à `t+1` (`target_direction = 1` si `r_{t+1} > 0`, sinon `0`).

1. **Baselines Communes :**
   * **Baseline Majoritaire** (classe dominante du Train : `51.92%` en Validation, `50.31%` en Test).
   * **Seuil aléatoire** (`50.00%`) et **SARIMAX(1,0,0)** issu du D03 (`52.78%` Validation, `50.31%` Test).
2. **Sélection stricte sur Validation (zéro fuite temporelle) :**
   * **Train (2018–2022, 1 265 séances) :** Entraînement des poids et fit du `StandardScaler`.
   * **Validation (2023–2024, 522 séances) :** Tuning des hyperparamètres et **sélection officielle du champion**.
   * **Test Gelé (2025–2026, 477 séances) :** Évaluation aveugle finale (jamais utilisée pour choisir un modèle).

---

## 2. Panier des 11 Variables Explicatives (`X_t`)

Chaque modèle ne prédit pas à partir d'une seule variable isolée : il reçoit **simultanément le vecteur complet** `X_t = [x1, ..., x11]` connu à la clôture de `t` (et une séquence glissante de 10 jours `[X_{t-9}, ..., X_t]` pour les modèles PyTorch `LSTM`, `GRU` et `1D-CNN`) :
* **Endogènes :** `r_qqq`, `r_qqq_lag1`, `r_qqq_lag2`, `r_qqq_lag5`
* **Exogènes (B01) :** `r_spy`, `r_spy_lag1`
* **Risque :** `vol_20`, **`garch_vol`** *(volatilité `σ_{t+1}` issue du Livrable D04)*
* **Techniques :** `rsi_14`, `sma_ratio`, `macd_diff`

---

## 3. Benchmark Complet : 12 Modèles ML + 4 Modèles Deep Learning PyTorch

### 3.1 Top Modèles sur Validation (2023–2024) — Base Officielle de Sélection

| Rang | Modèle | Famille | Accuracy / Hit Ratio | Macro F1 | ROC-AUC | Temps Fit (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **Logistic Regression L2 (Ridge)** | Linéaire | **52.87 %** | **45.14 %** | 50.34 % | 0.014 s |
| 2 | **Extra Trees** | Ensemble (Bagging) | **52.87 %** | 37.95 % | 50.78 % | 0.686 s |
| 3 | **PyTorch GRU** | **Deep Learning (PyTorch)** | **52.49 %** | 41.04 % | 51.46 % | 6.808 s |
| 4 | Decision Tree | Arbre | 52.49 % | 37.75 % | 49.78 % | 0.018 s |
| 5 | **PyTorch LSTM** | **Deep Learning (PyTorch)** | 52.11 % | 36.31 % | 51.52 % | 15.338 s |
| 6 | **Baseline Majoritaire** | **Baseline** | **51.92 %** | 34.17 % | 50.00 % | 0.001 s |
| 10 | **PyTorch 1D-CNN** | **Deep Learning (PyTorch)** | 51.53 % | 34.36 % | **53.55 %** | 2.274 s |
| 13 | Random Forest | Ensemble (Bagging) | 51.15 % | 40.24 % | 46.88 % | 0.969 s |
| 14 | **PyTorch MLP** | **Deep Learning (PyTorch)** | 50.57 % | 49.39 % | 49.52 % | 1.266 s |

*(L'ensemble des 17 modèles évalués — incluant Logistic L1, Ridge Classifier, Linear SVC, SVC RBF, Gaussian NB, KNN, AdaBoost et HistGradientBoosting — est détaillé dans [`reports/D05_ml_dl.md`](reports/D05_ml_dl.md).)*

### 3.2 Évaluation Hors-Échantillon sur le Test Gelé (2025–2026, 477 séances)

| Rang | Modèle | Famille | Accuracy / Hit Ratio | Macro F1 | ROC-AUC | Verdict vs Baseline |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **PyTorch GRU** | **Deep Learning (PyTorch)** | **50.73 %** | 43.37 % | 50.47 % | **Bat Baseline & SARIMAX** |
| **2** | **Random Forest** | **Ensemble (Bagging)** | **50.52 %** | 43.61 % | 48.14 % | **Bat Baseline & SARIMAX** |
| 3 | **Baseline Majoritaire** | **Baseline** | **50.31 %** | 33.47 % | 50.00 % | Référence passive |
| 5 | **PyTorch LSTM** | **Deep Learning (PyTorch)** | 50.31 % | 37.79 % | **50.90 %** | Égalité baseline |
| 12 | **Logistic L2 (Champion Validation)** | Linéaire | 49.48 % | 43.77 % | 49.31 % | Dégradation hors échantillon |

---

## 4. Visualisation d'Audit & Choix pour D06

![D05 — Benchmark Complet ML & Deep Learning PyTorch](reports/figures/D05_ml_dl_comparatif.png)

* **Champion Officiel (sélectionné sur Validation) :** **`Logistic_L2_Ridge`** (52.87 % en Validation, meilleur Macro-F1 parmi les ex æquo et temps de calcul minimal).
* **Meilleur Deep Learning temporel (PyTorch) :** **`PyTorch_GRU`** (52.49 % en Validation, **1er sur le Test Gelé à 50.73 %**, démontrant l'apport d'une vraie architecture séquentielle face au simple MLP à 49.90 %).
* **Apport du D04 :** `garch_vol` se classe **3ème variable la plus importante** du Random Forest (10.5 %).

> **Pour la version complète et les 17 modèles détaillés :** [Consulter le rapport D05](reports/D05_ml_dl.md) | **Code ML :** [`src/models/ml_models.py`](src/models/ml_models.py) | **Code PyTorch DL :** [`src/models/dl_models.py`](src/models/dl_models.py) | **Signaux :** [`data/processed/ml_predictions.csv`](data/processed/ml_predictions.csv)
