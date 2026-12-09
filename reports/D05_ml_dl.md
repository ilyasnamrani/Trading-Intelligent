# D05 — Machine Learning (12 Modèles) & Deep Learning PyTorch (4 Modèles)
## Projet : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY (Benchmark)

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Département d'Informatique — Faculté des Sciences — Université Mohammed V, Rabat**  
> **Date :** Décembre 2026  

---

## 1. Objectif et Critères d'Acceptation

1. **Objectif double du Livrable D05 :**
   * **Volet Classification :** prédire la direction du rendement à $t+1$ : $y_t = \mathbb{I}(r_{t+1} > 0) \in \{0, 1\}$.
   * **Volet Non-Classifiant (Régression) :** prédire directement l'amplitude du rendement logarithmique continu $\hat{r}_{t+1}$ (`target`), évalué par **RMSE**, **MAE**, **$R^2$**, **Corrélation** et **Hit Ratio directionnel** ($\hat{r}_{t+1} > 0$).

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

## 4. Benchmark Non-Classifiant (Régression sur le Rendement Continu $r_{t+1}$)

Afin de ne pas se limiter à une classification binaire (Hausse/Baisse ou Achat/Cash), nous évaluons **10 régresseurs ML** et **4 architectures PyTorch de régression** entraînés directement sur le rendement continu `target` ($r_{t+1}$) — avec `HuberLoss(delta=0.02)` côté PyTorch pour la robustesse aux rendements extrêmes — face à la **Baseline Moyenne Train** ($\bar{r}_{\text{train}}$).

### 4.1 Classement Régression sur Validation (2023–2024) — Sélection par RMSE minimal

| Rang | Modèle | Famille | RMSE (%) | MAE (%) | $R^2$ | Corrélation (%) | Hit Ratio (%) | Temps Fit (s) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Decision Tree Reg** | Arbre (Régression) | **1.9030 %** | 1.3796 % | **+0.0055** | +7.73 % | 52.30 % | 0.004 s |
| 2 | **Random Forest Reg** | Ensemble Bagging | 1.9043 % | 1.3839 % | +0.0042 | +6.83 % | 49.62 % | 0.247 s |
| 3 | **AdaBoost Reg** | Ensemble Boosting | 1.9061 % | 1.3808 % | +0.0023 | **+9.96 %** | 50.96 % | 0.176 s |
| 4 | **ElasticNet Regressor** | Linéaire (Régression) | 1.9067 % | **1.3767 %** | +0.0017 | +4.66 % | **53.45 %** | 0.002 s |
| 5 | **Lasso Regressor** | Linéaire (Régression) | 1.9070 % | 1.3784 % | +0.0013 | +4.11 % | 52.87 % | 0.001 s |
| 6 | **Ridge Regressor** | Linéaire (Régression) | 1.9074 % | 1.3777 % | +0.0009 | +4.03 % | 52.49 % | 0.002 s |
| 7 | **Baseline Moyenne Train** | **Baseline** | **1.9086 %** | 1.3818 % | -0.0003 | 0.00 % | 51.92 % | 0.001 s |
| 8 | Hist Gradient Boosting Reg | Ensemble Boosting | 1.9088 % | 1.3956 % | -0.0005 | +4.69 % | 47.70 % | 0.106 s |
| 9 | Extra Trees Reg | Ensemble Bagging | 1.9100 % | 1.3858 % | -0.0018 | +0.71 % | **54.60 %** | 0.159 s |
| 10 | **PyTorch LSTM Reg** | Deep Learning (PyTorch) | 1.9109 % | 1.3838 % | -0.0028 | -1.71 % | 48.08 % | 6.020 s |
| 11 | **PyTorch CNN 1D Reg** | Deep Learning (PyTorch) | 1.9127 % | 1.3829 % | -0.0046 | -1.30 % | 51.92 % | 6.899 s |
| 12 | **PyTorch MLP Reg** | Deep Learning (PyTorch) | 1.9147 % | 1.3889 % | -0.0067 | -3.33 % | 49.23 % | 2.082 s |
| 13 | **PyTorch GRU Reg** | Deep Learning (PyTorch) | 1.9225 % | 1.3885 % | -0.0150 | -2.59 % | 51.15 % | 8.803 s |
| 14 | KNN Regressor | Voisins (Régression) | 1.9308 % | 1.4082 % | -0.0237 | -3.75 % | 45.79 % | 0.002 s |
| 15 | SVR RBF | SVM / Noyau | 1.9774 % | 1.4373 % | -0.0737 | -1.11 % | 50.00 % | 0.100 s |

> **Sélection Régression (Validation) :**  
> **`Decision_Tree_Reg`** obtient le plus faible RMSE sur Validation ($1{,}9030\,\%$, $R^2 = +0{,}0055$), devant `Random_Forest_Reg` ($1{,}9043\,\%$) et les modèles linéaires régularisés (`ElasticNet` / `Lasso` / `Ridge` atteignent jusqu'à $53{,}45\,\%$ de Hit Ratio).

### 4.2 Évaluation Régression sur Test Gelé (2025–2026, 477 séances)

| Rang | Modèle | Famille | RMSE (%) | MAE (%) | $R^2$ | Corrélation (%) | Hit Ratio (%) | Verdict vs Baseline |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **PyTorch LSTM Reg** | **Deep Learning (PyTorch)** | **1.7264 %** | 1.2220 % | **-0.0011** | +2.00 % | 49.69 % | **Bat Baseline RMSE** |
| 2 | **Baseline Moyenne Train** | **Baseline** | **1.7301 %** | 1.2221 % | -0.0055 | 0.00 % | 50.31 % | Référence constante |
| 3 | **Lasso Regressor** | Linéaire (Régression) | 1.7301 % | **1.2210 %** | -0.0055 | +2.89 % | **53.46 %** | **Meilleur MAE & Hit Ratio** |
| 4 | AdaBoost Reg | Ensemble Boosting | 1.7305 % | 1.2240 % | -0.0059 | -8.32 % | 49.06 % | Proche baseline |
| 5 | ElasticNet / Ridge Regressor | Linéaire (Régression) | 1.7310–1.7316 % | 1.2221–1.2224 % | -0.0065 à -0.0072 | +2.25 à +2.92 % | 51.78–51.99 % | Bon compromis directionnel |
| 7 | Extra Trees / Random Forest Reg | Ensemble Bagging | 1.7371–1.7383 % | 1.2297–1.2314 % | -0.0136 à -0.0151 | -4.35 à -5.49 % | 48.43–49.48 % | Légère dégradation |
| 10 | PyTorch GRU / MLP / CNN 1D Reg | Deep Learning (PyTorch) | 1.7407–1.7471 % | 1.2262–1.2337 % | -0.0178 à -0.0253 | -6.42 à +2.29 % | 48.22–50.31 % | Sous baseline RMSE |
| 14 | Decision Tree Reg *(Champion Val)* | Arbre (Régression) | 1.7577 % | 1.2311 % | -0.0378 | -9.96 % | 49.69 % | Surapprentissage |

---

## 5. Justification du Choix et Enseignements Scientifiques

1. **Pourquoi `Logistic_L2_Ridge` (Classification) et `Decision_Tree_Reg` (Régression) gagnent sur Validation mais fléchissent sur Test ?**  
   Sur 2023–2024 (tendance haussière régulière), des frontières simples ou peu profondes capturent bien le régime. Sur 2025–2026, les changements de régime pénalisent les modèles figés sans ré-entraînement périodique.
2. **Apport spécifique des modèles non-classifiants :**  
   * Côté erreur quadratique sur Test, **`PyTorch_LSTM_Reg`** obtient le meilleur RMSE ($1{,}7264\,\%$ vs $1{,}7301\,\%$ pour la baseline).
   * Côté linéaires régularisés, **`Lasso_Regressor`** obtient à la fois la plus faible MAE ($1{,}2210\,\%$) et le meilleur **Hit Ratio directionnel ($53{,}46\,\%$)** sur le Test Gelé, tout en permettant à la stratégie D06 de filtrer les entrées selon le rendement espéré net des frais ($\hat{r}_{t+1} > \text{seuil}$).
3. **Pour le Livrable D06 (Backtesting) :**  
   L'application permet désormais de tester aussi bien les classifieurs (`Logistic_L2_Ridge`, `PyTorch_GRU`, `Random_Forest`) que les modèles non-classifiants (`PyTorch_LSTM_Reg`, `Lasso_Regressor`, `Ridge_Regressor`, `Decision_Tree_Reg`) avec le filtrage VaR/GARCH (D04).

---

## 6. Visualisations d'Audit

![D05 — Benchmark Classification ML & Deep Learning PyTorch](figures/D05_ml_dl_comparatif.png)

![D05 — Benchmark Non-Classifiant (Régression sur r_{t+1})](figures/D05_regression_comparatif.png)

---

## 7. Fichiers Livrés pour D05

* [`src/models/ml_models.py`](../src/models/ml_models.py) : Benchmarks complets Classification (12 ML) & Régression (10 ML) + orchestration D05.
* [`src/models/dl_models.py`](../src/models/dl_models.py) : Architectures temporelles PyTorch (`LSTM`, `GRU`, `1D-CNN`, `MLP`) en Classification (`BCEWithLogitsLoss`) et Régression (`HuberLoss`).
* [`data/processed/ml_predictions.csv`](../data/processed/ml_predictions.csv) : Prédictions et probabilités de classification (Val + Test).
* [`data/processed/ml_regression_predictions.csv`](../data/processed/ml_regression_predictions.csv) : Rendements continus prédits $\hat{r}_{t+1}$ (Val + Test).
* [`data/processed/d05_classification_metrics.csv`](../data/processed/d05_classification_metrics.csv) & [`data/processed/d05_regression_metrics.csv`](../data/processed/d05_regression_metrics.csv) : Tableaux consolidés des métriques.
* [`reports/figures/D05_ml_dl_comparatif.png`](figures/D05_ml_dl_comparatif.png) & [`reports/figures/D05_regression_comparatif.png`](figures/D05_regression_comparatif.png) : Figures d'audit à 4 panneaux.
