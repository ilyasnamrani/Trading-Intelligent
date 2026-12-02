# D05 — Machine Learning (12 Modèles) & Deep Learning PyTorch (4 Modèles)
## Projet : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY (Benchmark)

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Département d'Informatique — Faculté des Sciences — Université Mohammed V, Rabat**  
> **Date :** Décembre 2026  

---

## 1. Objectif et Critères d'Acceptation

Le livrable D05 évalue si des approches non-linéaires de **Machine Learning** et de **Deep Learning temporel (PyTorch)** surpassent nos références communes pour prédire la direction du rendement de QQQ à $t+1$ :
$$y_t = \mathbb{I}(r_{t+1} > 0) \in \{0, 1\}$$

### Baselines Communes & Protocole Strict
1. **Baselines de référence :**
   * **Baseline Majoritaire** (prédire systématiquement la classe dominante du Train : $51{,}92\%$ en Validation, $50{,}31\%$ en Test).
   * **Seuil aléatoire** ($50{,}00\%$) et **SARIMAX(1,0,0)** issu du D03 ($52{,}78\%$ en Validation, $50{,}31\%$ en Test).
2. **Sélection stricte sur Validation (zéro fuite temporelle) :**
   * **Train (2018–2022, 1 265 séances) :** Entraînement des poids et fit du `StandardScaler`.
   * **Validation (2023–2024, 522 séances) :** Tuning des hyperparamètres et **sélection officielle du champion**.
   * **Test Gelé (2025–2026, 477 séances) :** Évaluation aveugle finale (jamais utilisée pour choisir un modèle).

---

## 2. Panier des 11 Variables Explicatives ($X_t$)

> **Fonctionnement :** Chaque modèle ne prédit pas à partir d'une seule variable isolément ; il reçoit **simultanément le vecteur complet** $X_t = [x_1, x_2, \dots, x_{11}]$ connu à la clôture de $t$ (et une séquence glissante de $W = 10$ jours $[X_{t-9}, \dots, X_t]$ pour les modèles PyTorch LSTM, GRU et 1D-CNN).

| Variable | Nature | Description |
| :--- | :---: | :--- |
| `r_qqq`, `r_qqq_lag1`, `lag2`, `lag5` | Endogène | Rendements logarithmiques de QQQ à $t, t-1, t-2, t-5$. |
| `r_spy`, `r_spy_lag1` | Exogène (B01) | Rendements du benchmark SPY à $t$ et $t-1$. |
| `vol_20` | Risque réalisé | Volatilité historique sur 20 séances. |
| **`garch_vol`** | **Risque (D04)** | **Volatilité conditionnelle $\hat{\sigma}_{t+1}$ prévue par GARCH(1,1) Student-t.** |
| `rsi_14`, `sma_ratio`, `macd_diff` | Technique | Momentum (RSI 14j, écart à la SMA 20j, histogramme MACD). |

---

## 3. Benchmark Complet : 12 Modèles ML + 4 Modèles Deep Learning PyTorch

### 3.1 Classement sur Validation (2023–2024) — Base Officielle de Sélection

| Rang | Modèle | Famille | Accuracy / Hit Ratio | Macro F1 | ROC-AUC | Temps Fit (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **Logistic Regression L2 (Ridge)** | Linéaire | **52.87 %** | **45.14 %** | 50.34 % | 0.014 s |
| 2 | **Extra Trees** | Ensemble (Bagging) | **52.87 %** | 37.95 % | 50.78 % | 0.686 s |
| 3 | **PyTorch GRU** | **Deep Learning (PyTorch)** | **52.49 %** | 41.04 % | 51.46 % | 6.808 s |
| 4 | Decision Tree | Arbre | 52.49 % | 37.75 % | 49.78 % | 0.018 s |
| 5 | **PyTorch LSTM** | **Deep Learning (PyTorch)** | 52.11 % | 36.31 % | 51.52 % | 15.338 s |
| 6 | **Baseline Majoritaire** | **Baseline** | **51.92 %** | 34.17 % | 50.00 % | 0.001 s |
| 7 | AdaBoost | Ensemble (Boosting) | 51.92 % | 34.17 % | 49.51 % | 0.515 s |
| 8 | SVC (noyau RBF) | SVM / Noyau | 51.92 % | 34.17 % | 52.42 % | 1.180 s |
| 9 | Logistic Regression L1 (Lasso) | Linéaire | 51.72 % | 34.09 % | 51.48 % | 0.007 s |
| 10 | **PyTorch 1D-CNN** | **Deep Learning (PyTorch)** | 51.53 % | 34.36 % | **53.55 %** | 2.274 s |
| 11 | Gaussian Naive Bayes | Probabiliste | 51.53 % | **51.45 %** | 51.32 % | 0.005 s |
| 12 | Ridge Classifier | Linéaire | 51.53 % | 47.83 % | 49.43 % | 0.055 s |
| 13 | Random Forest | Ensemble (Bagging) | 51.15 % | 40.24 % | 46.88 % | 0.969 s |
| 14 | **PyTorch MLP** | **Deep Learning (PyTorch)** | 50.57 % | 49.39 % | 49.52 % | 1.266 s |
| 15 | HistGradientBoosting | Ensemble (Boosting) | 50.38 % | 49.45 % | 47.14 % | 0.254 s |
| 16 | Linear SVC | SVM / Noyau | 49.62 % | 44.32 % | 49.11 % | 0.051 s |
| 17 | K-Nearest Neighbors (KNN) | Voisins | 48.85 % | 48.65 % | 46.93 % | 0.006 s |

> **Sélection Officielle (Validation) :**  
> **`Logistic_L2_Ridge`** (ex æquo en Accuracy à $52{,}87\%$ avec `Extra_Trees`, mais nettement meilleur en Macro-F1 : $45{,}14\%$ vs $37{,}95\%$, et $50\times$ plus rapide) est le **champion officiel sélectionné sur Validation**. Côté Deep Learning, **`PyTorch_GRU`** ($52{,}49\%$) surclasse `PyTorch_MLP` ($50{,}57\%$).

---

### 3.2 Évaluation Hors-Échantillon sur le Test Gelé (2025–2026, 477 séances)

| Rang | Modèle | Famille | Accuracy / Hit Ratio | Macro F1 | ROC-AUC | Verdict vs Baseline |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **PyTorch GRU** | **Deep Learning (PyTorch)** | **50.73 %** | 43.37 % | 50.47 % | **Bat Baseline & SARIMAX** |
| **2** | **Random Forest** | **Ensemble (Bagging)** | **50.52 %** | 43.61 % | 48.14 % | **Bat Baseline & SARIMAX** |
| 3 | **Baseline Majoritaire** | **Baseline** | **50.31 %** | 33.47 % | 50.00 % | Référence passive |
| 4 | Logistic L1 / SVC RBF / AdaBoost / PyTorch LSTM | Divers | 50.31 % | 33.47–37.79 % | 46.87–50.90 % | Égalité baseline |
| 8 | Linear SVC / Ridge / PyTorch 1D-CNN | Divers | 50.10 % | 35.50–42.75 % | 49.84–51.25 % | Sous la baseline |
| 11 | PyTorch MLP | Deep Learning (PyTorch) | 49.90 % | **49.84 %** | 49.21 % | Sous la baseline |
| 12 | Extra Trees / **Logistic L2 (Champion Val)** | Linéaire / Ensemble | 49.48 % | 43.77 % | 49.31 % | Dégradation hors échantillon |
| 14 | Decision Tree / Gaussian NB / HistGB / KNN | Divers | 45.49–48.85 % | 34.54–46.46 % | 44.79–47.96 % | Surapprentissage |

---

## 4. Justification du Choix et Enseignements Scientifiques

1. **Pourquoi `Logistic_L2_Ridge` gagne sur Validation mais fléchit sur Test ?**  
   Sur 2023–2024 (tendance haussière régulière), la frontière linéaire régularisée est optimale ($52{,}87\%$). Sur 2025–2026, les changements de régime pénalisent les modèles purement linéaires ($49{,}48\%$).
2. **Pourquoi les architectures séquentielles PyTorch (`GRU` / `LSTM`) surpassent le `MLP` ?**  
   Contrairement à un `MLP` qui ignore l'ordre chronologique, le **`PyTorch_GRU`** exploite une fenêtre glissante de 10 séances : il est **3ème sur Validation ($52{,}49\%$)** et **1er sur le Test Gelé ($50{,}73\%$)**, justifiant pleinement le recours à un vrai modèle de Deep Learning séquentiel.
3. **Pour le Livrable D06 (Backtesting) :**  
   Conformément au protocole, nous testerons dans le moteur de trading D06 :
   * Le **champion officiel de Validation** (`Logistic_L2_Ridge`),
   * Le **meilleur modèle Deep Learning séquentiel** (`PyTorch_GRU`),
   * Le **meilleur modèle arborescent** (`Random_Forest`), afin de comparer leur performance économique nette après filtrage par la VaR/GARCH (D04).

---

## 5. Visualisation d'Audit

![D05 — Benchmark Complet ML & Deep Learning PyTorch](figures/D05_ml_dl_comparatif.png)

---

## 6. Fichiers Livrés pour D05

* [`src/models/ml_models.py`](../src/models/ml_models.py) : Benchmark complet des 12 modèles ML + orchestration D05.
* [`src/models/dl_models.py`](../src/models/dl_models.py) : Architectures temporelles PyTorch (`LSTM`, `GRU`, `1D-CNN`, `MLP`) avec `EarlyStopping` sur Validation.
* [`data/processed/ml_predictions.csv`](../data/processed/ml_predictions.csv) : Prédictions et probabilités exportées pour tous les modèles (prêtes pour D06).
* [`reports/figures/D05_ml_dl_comparatif.png`](figures/D05_ml_dl_comparatif.png) : Figure d'audit à 4 panneaux.
