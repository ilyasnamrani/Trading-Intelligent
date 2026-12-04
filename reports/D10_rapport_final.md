# Rapport Final — QUANT LAB : De la Donnée de Marché à une Application de Trading Quantitatif
## Projet Intégrateur : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY (Benchmark)

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Département d'Informatique — Faculté des Sciences — Université Mohammed V, Rabat**  
> **Édition :** Décembre 2026  

---

## Table des Matières
1. [Cadrage Scientifique & Architecture du Système (D01)](#1-cadrage-scientifique--architecture-du-système-d01)
2. [Données Réelles, Audit Automatique & Traçabilité (D02)](#2-données-réelles-audit-automatique--traçabilité-d02)
3. [Économétrie de la Moyenne : ARIMA, SARIMA & SARIMAX (D03)](#3-économétrie-de-la-moyenne--arima-sarima--sarimax-d03)
4. [Modélisation du Risque : ARCH, GARCH(1,1), VaR & Expected Shortfall (D04)](#4-modélisation-du-risque--arch-garch11-var--expected-shortfall-d04)
5. [Machine Learning (12 Modèles) & Deep Learning PyTorch (4 Modèles) (D05)](#5-machine-learning-12-modèles--deep-learning-pytorch-4-modèles-d05)
6. [Stratégie Quantitative, Backtesting & Expérience Distinctive B01 (D06)](#6-stratégie-quantitative-backtesting--expérience-distinctive-b01-d06)
7. [Application Web Interactive Streamlit & Paper Trading (D07 & D08)](#7-application-web-interactive-streamlit--paper-trading-d07--d08)
8. [Reproductibilité, Tests Automatisés & Sécurité (D09)](#8-reproductibilité-tests-automatisés--sécurité-d09)
9. [Limites Reconnues & Perspectives d'Amélioration](#9-limites-reconnues--perspectives-damélioration)
10. [Matrice des Contributions du Binôme & Conclusion Générale](#10-matrice-des-contributions-du-binôme--conclusion-générale)

---

## 1. Cadrage Scientifique & Architecture du Système (D01)

### 1.1 Contexte et Question de Recherche (Variante B01)
Le projet **QUANT LAB** vise à concevoir un logiciel de trading quantitatif complet, reproductible et scientifiquement défendable, appliqué à l'ETF **`QQQ`** (*Invesco QQQ Trust*, répliquant les 100 plus grandes entreprises non financières du Nasdaq), comparé au benchmark commun **`SPY`** (*SPDR S&P 500 ETF Trust*).

La question scientifique spécifique assignée à la variante **B01** est :
> *« Les modèles anticipant le risque améliorent-ils les décisions de trading sur un ETF technologique volatil ? »*

### 1.2 Règles Communes & Contraintes Opérationnelles
* **Capital initial :** 100 000 USD virtuels (aucun argent réel).
* **Fréquence & Horodatage :** Données journalières ajustées. Décision prise après la clôture de la séance $t$ sur des informations strictement observables à $t$, et exécution à l'ouverture de la séance suivante $t+1$.
* **Opérations autorisées :** Long / Cash uniquement ($w_t \in [0, 1]$). Aucune vente à découvert (*short*), aucun emprunt (*no leverage*).
* **Découpage temporel étanche (figé avant tout entraînement) :**
  * **Apprentissage (Train) :** `2018-01-01` $\rightarrow$ `2022-12-31`
  * **Validation :** `2023-01-01` $\rightarrow$ `2024-12-31` (réglage des hyperparamètres et sélection)
  * **Test Final Gelé :** `2025-01-01` $\rightarrow$ `2026-10-30` (évaluation aveugle hors échantillon)

### 1.3 Architecture Modulaire du Dépôt
```text
├── app.py                        # Application Web Streamlit (6 espaces obligatoires)
├── configs/frozen_config.json    # Paramètres gelés, seed=42 et dates de split
├── data/
│   ├── raw/                      # Snapshots locaux datés (QQQ_raw.csv, SPY_raw.csv)
│   └── processed/                # features.csv, garch_volatility.csv, ml_predictions.csv, journaux CSV & audit JSON
├── src/
│   ├── data.py                   # D02 : Ingestion, audit automatique, nettoyage & features
│   ├── risk.py                   # D04 : ARCH-LM, McLeod-Li, GARCH(1,1), VaR/ES & Kupiec
│   ├── strategy.py               # D06 : Règles écrites, coupe-circuit VaR & sizing GARCH
│   ├── backtest.py               # D06 : Moteur d'ordres simulés, frais 0.10%/0.20%, régimes B01
│   ├── paper.py                  # D07/D08 : Simulation Paper Trading (DEMO & Live)
│   └── models/
│       ├── econometric.py        # D03 : Baselines, ADF, ARIMA, SARIMA, SARIMAX
│       ├── ml_models.py          # D05 : 12 classifieurs ML + orchestration benchmark
│       └── dl_models.py          # D05 : PyTorch LSTM, GRU, 1D-CNN & MLP temporels
├── tests/                        # D09 : Tests unitaires & E2E (7/7 validés)
└── reports/                      # Rapports D01–D10 et figures d'audit
```

---

## 2. Données Réelles, Audit Automatique & Traçabilité (D02)

### 2.1 Ingestion et Photographie Locale Reproductible
Les séries journalières ajustées des dividendes et splits (*auto-adjust*) ont été collectées pour **QQQ** et **SPY** du `2018-01-02` au `2026-10-30` (**2 304 séances brutes**, soit **2 283 séances exploitables** après calcul des retards et de la volatilité glissante sur 20 jours). Un snapshot local figé permet une exécution complète hors-ligne.

### 2.2 Audit Qualité Automatique à Chaque Ingestion (`ingest_and_audit`)
Afin de garantir l'intégrité des futures séances (Streamlit D07 et Paper Trading D08), [`src/data.py`](../src/data.py) exécute systématiquement la fonction `ingest_and_audit()` à chaque chargement ou renouvellement de données :
1. **Contrôles en 5 points (`audit_quality`) :** valeurs manquantes (NaN), doublons d'index horodatés, cohérence OHLC ($Low \le Open, Close \le High$), volumes nuls et rendements extrêmes ($> \pm 15\%$). Sur QQQ, 0 anomalie critique a été détectée.
2. **Traçabilité persistante (`save_audit_record`) :** chaque exécution consigne un rapport JSON horodaté dans `data/processed/audit_history.json`, même lorsque le dataset est propre.
3. **Nettoyage conservateur (`clean_data`) :** tri chronologique, dédoublonnage et report `ffill(limit=1)` sans fuite temporelle.

### 2.3 Définition des Rendements et Variable Cible
Les rendements logarithmiques quotidiens sont définis par :
$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$
La variable cible `target` est explicitement décalée d'une séance (`r_qqq.shift(-1)`), garantissant qu'aucune information de la séance $t+1$ ne puisse influencer la décision prise à la clôture $t$.

![D02 — Audit des données : QQQ vs SPY](figures/D02_audit_donnees.png)

---

## 3. Économétrie de la Moyenne : ARIMA, SARIMA & SARIMAX (D03)

### 3.1 Stationnarité (Test ADF)
Le test de Dickey-Fuller Augmenté sur `r_qqq` (Train 2018–2022, 1 284 séances) rejette massivement l'hypothèse de racine unitaire ($ADF = -35{,}9390$, $p < 10^{-15}$). La série des rendements est stationnaire : l'ordre d'intégration retenu est **$d = 0$**.

### 3.2 Sélection ARIMA(p, 0, q) par Parcimonie (BIC)
Une grille exhaustive $(p, q) \in \{0,1,2,3\}^2$ conduit à un ex æquo exact entre `ARIMA(1,0,0)` et `ARIMA(0,0,1)` ($\hat{L} = 3362{,}75$, $\text{AIC} = -6719{,}51$, $\text{BIC} = -6704{,}04$).  
Nous retenons **`ARIMA(1, 0, 0)`** ($r_t = c + \phi_1 r_{t-1} + \varepsilon_t$) pour deux raisons scientifiques :
1. **Observabilité directe :** $\text{AR}(1)$ relie $r_t$ au rendement réel observable de la veille $r_{t-1}$, là où $\text{MA}(1)$ dépend d'un résidu passé non observable $\varepsilon_{t-1}$.
2. **Extension naturelle vers SARIMAX** avec la variable exogène retardée `r_spy_lag1`.

### 3.3 Rejet Statistique de la Saisonnalité (SARIMA)
Sur des données journalières (5 séances par semaine), nous avons testé la saisonnalité hebdomadaire ($s = 5$), mensuelle ($s = 21$) et une ANOVA par jour de la semaine :
* `ARIMA(1,0,0)` : **BIC = -6704.04**
* `SARIMA(1,0,0)×(1,0,1)₅` : BIC = -6695.07 (**Rejeté**, +8.97 BIC)
* `SARIMA(1,0,0)×(1,0,1)₂₁` : BIC = -6689.99 (**Rejeté**, +14.05 BIC)
* **ANOVA par jour de la semaine :** $F = 1{,}4542$, **$p = 0{,}2139 > 0{,}05$** (aucun effet lundi/vendredi significatif).

Conformément aux consignes, la composante saisonnière est rejetée : notre modèle exogène est donc formellement **`SARIMAX(1, 0, 0) × (0, 0, 0)₀`** avec `r_spy_lag1`.

### 3.4 Performances Hors-Échantillon et Validation des Résidus
| Période | Modèle | RMSE | MAE | Hit Ratio |
| :--- | :--- | :---: | :---: | :---: |
| **Validation (2023–2024)** | Baseline Moyenne | 0.019104 | 0.013838 | 52.02 % |
| | ARIMA(1, 0, 0) | 0.019100 | 0.013839 | 52.21 % |
| | **SARIMAX(1, 0, 0) + SPY** | **0.019086** | **0.013819** | **52.78 %** |
| **Test Gelé (2025–2026)** | Baseline Moyenne | 0.017280 | 0.012191 | 50.10 % |
| | ARIMA(1, 0, 0) | 0.017280 | 0.012189 | 50.10 % |
| | **SARIMAX(1, 0, 0) + SPY** | **0.017273** | **0.012185** | **50.31 %** |

Le test de Ljung-Box (lag 10) confirme la blancheur linéaire des résidus (`p = 0.4994` pour ARIMA, `p = 0.4833` pour SARIMAX). Cependant, l'erreur reste dominée par la volatilité du marché ($\text{RMSE} \approx 1{,}7\% - 1{,}9\%$), motivant le passage au module de risque D04.

![D03 — Évaluation Économétrique](figures/D03_econometrie_comparatif.png)

---

## 4. Modélisation du Risque : ARCH, GARCH(1,1), VaR & Expected Shortfall (D04)

### 4.1 Diagnostic d'Hétéroscédasticité (Phase 1)
Sur l'échantillon d'apprentissage (2018–2022), le test ARCH-LM d'Engle à 20 retards (1 mois boursier) donne $p = 0{,}0740$, tandis que le test de **Ljung-Box sur les rendements centrés au carré $r_t^2$ (test de McLeod-Li)** à 20 retards rejette formellement l'homoscédasticité ($Q = 32{,}0520$, **$p = 0{,}0427 < 0{,}05$**), prouvant l'existence de *clusters de volatilité*.

### 4.2 Estimation GARCH(1,1) : Normale vs Student-t (Phase 2)
$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

| Paramètre / Critère | GARCH(1,1) — Normale | GARCH(1,1) — Student-t |
| :--- | :---: | :---: |
| $\omega$ (plancher) | 0.001365 | 0.033107 |
| $\alpha$ (réactivité) | 0.000000 | 0.000000 |
| $\beta$ (persistance) | 0.999992 | 0.989106 |
| $\alpha + \beta$ (stationnarité $< 1$) | 0.999993 | **0.989106** |
| $\nu$ (degrés de liberté) | — | **4.04** |
| AIC | 5092.54 | **4847.12** |
| **BIC** | 5113.17 | **4872.91 (Retenu)** |

Un $\nu = 4{,}04$ confirme de fortes queues épaisses (*fat tails*) sur le Nasdaq-100.

### 4.3 Prévisions de Risque & Backtesting de Kupiec (Phases 3 & 4)
Sur les **998 séances hors-échantillon** (521 Validation + 477 Test) :
* **Volatilité quotidienne prévue $\hat{\sigma}_{t+1}$ :** moyenne **1.76 %** ($\approx 27{,}9\%$ annualisé), min 1.73 %, max 2.50 %.
* **VaR 95 % :** moyenne **3.65 %** (ES 95% = **5.46 %**) $\rightarrow$ 21 dépassements observés (**2.10 %** vs 5.0 % nominal), soit un comportement **conservateur** protecteur du capital.
* **VaR 99 % :** moyenne **6.39 %** (ES 99% = **8.82 %**) $\rightarrow$ 9 dépassements observés (**0.90 %** vs 1.0 % nominal), **VALIDÉE par le test POF de Kupiec ($p = 0{,}7512 > 0{,}05$)**.

![D04 — Module de Risque : GARCH(1,1), VaR et Backtesting](figures/D04_risk_analysis.png)

---

## 5. Machine Learning (12 Modèles) & Deep Learning PyTorch (4 Modèles) (D05)

### 5.1 Protocole et Variables ($X_t$)
Chaque modèle reçoit simultanément le vecteur complet de **11 variables** connues à la clôture $t$ (`r_qqq`, `r_qqq_lag1/2/5`, `r_spy`, `r_spy_lag1`, `vol_20`, **`garch_vol`**, `rsi_14`, `sma_ratio`, `macd_diff`) pour prédire $y_t = \mathbb{I}(r_{t+1} > 0)$. Les modèles séquentiels PyTorch (`LSTM`, `GRU`, `1D-CNN`) reçoivent une fenêtre glissante de $W = 10$ séances. Le `StandardScaler` est ajusté **exclusivement sur le Train**, les hyperparamètres et l'`EarlyStopping` **exclusivement sur la Validation**.

### 5.2 Synthèse du Benchmark (17 Modèles)
* **Sélection Officielle sur Validation (2023–2024) :**
  * **#1 Validation :** **`Logistic_L2_Ridge`** (**52.87 %** Accuracy, Macro-F1 **45.14 %**, 0.014 s), devançant `Extra_Trees` (52.87 %, Macro-F1 37.95 %) et la `Baseline_Majoritaire` (51.92 %).
  * **Meilleur Deep Learning PyTorch en Validation :** **`PyTorch_GRU`** (**52.49 %** Accuracy, 51.46 % ROC-AUC), supérieur à `PyTorch_MLP` (50.57 %).
* **Évaluation Aveugle sur Test Gelé (2025–2026) :**
  * **#1 Test Gelé :** **`PyTorch_GRU`** (**50.73 %**, Macro-F1 **47.75 %**, AUC **50.89 %**).
  * **#2 Test Gelé :** **`Random_Forest`** (**50.52 %**, Macro-F1 **43.61 %**), où la variable **`garch_vol`** du D04 se classe **3ème variable la plus importante** (10.5 %).
  * Tous deux battent la `Baseline_Majoritaire` (50.31 %) et `SARIMAX` (50.31 %), tandis que `Logistic_L2_Ridge` redescend à 49.48 %.

![D05 — Benchmark Complet ML & Deep Learning PyTorch](figures/D05_ml_dl_comparatif.png)

---

## 6. Stratégie Quantitative, Backtesting & Expérience Distinctive B01 (D06)

### 6.1 Règles Écrites & Coûts
La décision prise à $t$ est exécutée à $t+1$ sur un capital de **100 000 USD** avec des coûts nominaux de **0,10 % par côté** (0,05 % frais + 0,05 % glissement) et un test de sensibilité à **0,20 % par côté**. Les seuils calibrés sur Validation sont $\theta_{\text{achat}} = 0{,}50$ (`Logistic_L2_Ridge`) et $0{,}49$ (`PyTorch_GRU`, `Random_Forest`), $\sigma_{\text{cible}} = 2{,}00\%$, et coupe-circuit $\text{VaR}_{95\%} = 4{,}50\%$.

### 6.2 Résultats sur le Test Gelé (2025–2026)
* Hypothèse de taux sans risque : $r_f = 0$ (0 %, rendement excédentaire pur par rapport au Cash).

| Stratégie | Capital Final ($) | Rend. Total | Vol. Ann. | Sharpe | Max Drawdown | VaR 95% Portf. | Nb Ordres | Frais ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold SPY (Benchmark)** | **112 448.23** | +12.45 % | 18.61 % | **0.426** | -31.63 % | 1.53 % | 1 | 100.00 |
| **100% Cash (Sans Risque)** | **100 000.00** | 0.00 % | 0.00 % | 0.000 | **0.00 %** | 0.00 % | 0 | 0.00 |
| **Random Forest (Fixe Sans GARCH)** | 72 359.62 | -27.64 % | 26.49 % | -0.511 | -51.59 % | 2.48 % | 31 | 2 648.75 |
| **PyTorch GRU (Fixe Sans GARCH)** | 71 669.47 | -28.33 % | 25.87 % | -0.549 | -49.62 % | 2.40 % | 35 | 3 225.19 |
| **Random Forest + GARCH (B01)** | 70 860.51 | -29.14 % | 26.31 % | -0.558 | -51.30 % | 2.47 % | 36 | 2 714.81 |
| **PyTorch GRU + GARCH (B01)** | 69 901.24 | -30.10 % | **25.67 %** | -0.606 | **-49.42 %** | **2.37 %** | 45 | 3 631.04 |
| **Buy & Hold QQQ (Actif cible)** | 69 515.85 | -30.48 % | 27.12 % | -0.571 | -52.96 % | 2.55 % | 1 | 100.00 |
| **Logistic L2 + GARCH (B01)** | 57 440.01 | -42.56 % | 24.63 % | -1.063 | -55.83 % | 2.28 % | 117 | 8 918.55 |

* **Sensibilité à coûts doublés (0,20 %/côté) :** `Random Forest + GARCH` finit à **68 550.86 \$** (5 350.51 \$ de frais), `PyTorch GRU + GARCH` à **67 080.25 \$** (7 129.51 \$ de frais), et `Logistic L2 + GARCH` s'effondre à **51 191.24 \$** (16 983.06 \$ de frais).
* **Expérience Distinctive B01 (Régime Calme vs Agité) :** En régime agité (255 séances), le filtre GARCH abaisse la volatilité (`24,44 %` vs `24,82 %`) et le niveau d'exposition (`94,1 %` vs `95,3 %`).

### 6.3 Réponse à la Question Scientifique B01
Sur un actif fortement baissier en 2025–2026 (`QQQ` à $-30{,}48\%$), **l'anticipation du risque par GARCH améliore les propriétés défensives** (baisse systématique de la volatilité annualisée, du Max Drawdown et de la VaR portefeuille), et les modèles à faible *turnover* (`Random_Forest`, `PyTorch_GRU`) surperforment le *Buy & Hold QQQ*. Toutefois, la précision directionnelle quotidienne seule ne suffit pas à compenser une forte tendance baissière sans règle d'exposition plus conservatrice ou filtre de tendance long terme.

![D06 — Backtesting & Stratégie Quantitative](figures/D06_backtest_comparatif.png)

---

## 7. Application Web Interactive Streamlit & Paper Trading (D07 & D08)

### 7.1 Application Web ([`app.py`](../app.py))
L'application Streamlit propose les **6 espaces fonctionnels obligatoires** (`01 — Market Data` à `06 — Paper Trading`), avec un **Mode DEMO hors-ligne** activé par défaut (garantissant une démonstration complète sans réseau) et un **Mode Live** avec bascule automatique sécurisée.

### 7.2 Simulation de Paper Trading (10 Séances Documentées)
Sur les **10 dernières séances observées** après gel des modèles (`2026-10-16` au `2026-10-29`), le modèle gelé `PyTorch_GRU + GARCH` génère **+4,98 %** (capital passant de **100 000,00 \$** à **104 977,58 \$**, avec **100,00 \$** de frais sur 1 seul ordre initial). Le journal complet est exportable dans [`data/processed/paper_trading_journal.csv`](../data/processed/paper_trading_journal.csv).

---

## 8. Reproductibilité, Tests Automatisés & Sécurité (D09)

* **Configuration gelée :** [`configs/frozen_config.json`](../configs/frozen_config.json) (`seed = 42`, splits, coûts, seuils).
* **Environnement & Sécurité :** [`requirements.txt`](../requirements.txt), [`.gitignore`](../.gitignore), [`.env.example`](../.env.example) (aucun `.env` ni secret dans le dépôt).
* **Tests automatisés :** **7/7 tests validés** (`test_backtest.py` et `test_pipeline_e2e.py`) vérifiant l'absence de NaN, l'absence de *lookahead bias*, la positivité GARCH, les bornes $[0\%, 100\%]$, les frais exacts et le Paper Trading.

---

## 9. Limites Reconnues & Perspectives d'Amélioration

1. **Absence de filtre de tendance macro-directionnel :** Le *Volatility Targeting* à $\sigma_{\text{cible}} = 2{,}00\%$ calibré sur une Validation haussière (2023–2024) s'est révélé trop permissif sur un marché Test baissier (2025–2026). L'ajout d'un filtre de tendance (ex. $P_t > \text{SMA}_{200}$) ou d'un $\sigma_{\text{cible}}$ plus prudent ($1{,}2\% - 1{,}5\%$) favoriserait le repli en Cash.
2. **Faible ratio signal/bruit quotidien :** Des rendements journaliers sur QQQ ont une prévisibilité intrinsèque limitée ($\approx 51\% - 53\%$), rendant les modèles à fort *turnover* (`Logistic_L2_Ridge`) vulnérables aux frais.
3. **Paramètre $\alpha$ de GARCH(1,1) Student-t :** La très forte persistance ($\beta = 0{,}989$) et les queues épaisses ($\nu = 4{,}04$) absorbent la réactivité instantanée ($\alpha \approx 0$). Des extensions asymétriques (GJR-GARCH / EGARCH) pourraient mieux capter l'effet de levier des chocs négatifs.

---

## 10. Matrice des Contributions du Binôme & Conclusion Générale

| Module / Livrable | Namrani Ilyas | Atattou Youssef |
| :--- | :---: | :---: |
| **D01 — Cadrage, architecture & dépôt GitHub** | Co-conception & repo | Co-conception & specs B01 |
| **D02 — Ingestion, audit automatique & features** | Pipeline `data.py` & audit | Validation & visualisations |
| **D03 — Économétrie (ARIMA, SARIMA, SARIMAX)** | Implémentation `econometric.py` | Analyse statistique & rapport |
| **D04 — Module de Risque (GARCH, VaR, Kupiec)** | Implémentation `risk.py` | Validation Kupiec & rapport |
| **D05 — Machine Learning (12) & PyTorch DL (4)** | Benchmark ML & PyTorch | Analyse comparative & rapport |
| **D06 — Stratégie, Backtest & Régimes B01** | `strategy.py` & `backtest.py` | Sensibilité coûts & rapport |
| **D07 & D08 — App Streamlit (6 vues) & Paper Trading** | `app.py` & `paper.py` | Tests parcours & journal D08 |
| **D09 & D10 — Reproductibilité, Tests & Soutenance** | `tests/` & `frozen_config.json` | Rapport final & slides |

### Conclusion Générale
Ce projet démontre qu'une chaîne quantitative rigoureuse ne repose pas sur la recherche illusoire d'une « prédiction miracle », mais sur l'alliance entre **honnêteté expérimentale** (zéro fuite temporelle, sélection stricte sur Validation), **maîtrise du risque** (GARCH Student-t, VaR validée par Kupiec) et **contrôle opérationnel des coûts** (faible *turnover*, repli légitime en Cash).
