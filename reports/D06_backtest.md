# D06 — Stratégie de Trading & Backtesting (Simulation de Portefeuille)
## Projet : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY (Benchmark)

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Département d'Informatique — Faculté des Sciences — Université Mohammed V, Rabat**  
> **Date :** Décembre 2026  

---

## 1. Objectif du Livrable D06

Le livrable D06 connecte l'ensemble des modules précédents (**D02** données propres, **D04** risque GARCH/VaR, **D05** signaux ML/PyTorch) dans un **moteur d'ordres simulés réaliste** afin de répondre directement à la question scientifique de la variante **B01** :
> *« Les modèles anticipant le risque (GARCH / VaR) améliorent-ils les décisions sur un ETF technologique volatil (QQQ) ? »*

---

## 2. Règles Décisionnelles Écrites et Contraintes du Protocole

Les règles sont formalisées dans [`src/strategy.py`](../src/strategy.py) et exécutées dans [`src/backtest.py`](../src/backtest.py) :

1. **Horodatage sans fuite temporelle :** Décision calculée après la clôture $t$ (uniquement sur des données $\le t$), exécutée à l'ouverture de la séance suivante $t+1$.
2. **Capital & Exposition :** Capital initial de **100 000 USD** ; stratégie **Long / Cash uniquement** ($w_t \in [0, 1]$, soit entre 0 % et 100 %, aucun emprunt, aucune vente à découvert).
3. **Règle d'achat / retour en Cash :**
   * Si $P(r_{t+1} > 0) \le \theta_{\text{achat}}$ $\rightarrow$ **$w_t = 0$ (100 % Cash / USD)** pour préserver le capital et éviter des frais inutiles.
   * Sinon :
     * **Mode Fixe (Sans GARCH) :** $w_t = 1$ (100 % investi).
     * **Mode Dynamique (Avec GARCH + VaR) :**
       * Coupe-circuit VaR : si $\text{VaR}_{95, t+1} > 0{,}045$ (4,50 %), repli tactique en Cash ($w_t = 0$).
       * *Volatility Targeting* :
         $$w_t = \min\left(1{,}0,\ \frac{\sigma_{\text{cible}}}{\hat{\sigma}_{t+1}}\right)$$
4. **Coûts de transaction :**
   * **Scénario nominal :** **0,05 %** frais + **0,05 %** glissement = **0,10 % par côté**.
   * **Scénario de sensibilité :** Coûts doublés = **0,20 % par côté** (0,40 % aller-retour).
5. **Calibration stricte sur Validation (2023–2024) :**  
   Les seuils optimaux retenus sur Validation sont $\theta_{\text{achat}} = 0{,}50$ (`Logistic_L2_Ridge`) et $\theta_{\text{achat}} = 0{,}49$ (`PyTorch_GRU`, `Random_Forest`), avec $\sigma_{\text{cible}} = 2{,}00$ % (`0.02`) et `var_limit = 4.50 %`.

---

## 3. Résultats du Backtest sur le Test Gelé (2025–2026, 477 séances)

*Hypothèse de taux sans risque pour le ratio de Sharpe : $r_f = 0$ (0 %, rendement excédentaire pur par rapport au Cash).*

### 3.1 Tableau Comparatif Global (Coûts Nominaux : 0,10 % par côté)

| Stratégie | Capital Final ($) | Rend. Total | Rend. Ann. | Vol. Ann. | Sharpe | Max Drawdown | VaR 95% Portf. | Nb Ordres | Frais Totaux ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold SPY (Benchmark)** | **112 448.23** | +12.45 % | +6.39 % | 18.61 % | **0.426** | -31.63 % | 1.53 % | 1 | 100.00 |
| **100% Cash (Sans Risque)** | **100 000.00** | 0.00 % | 0.00 % | 0.00 % | 0.000 | **0.00 %** | 0.00 % | 0 | 0.00 |
| **Random Forest (Fixe Sans GARCH)** | 72 359.62 | -27.64 % | -15.71 % | 26.49 % | -0.511 | -51.59 % | 2.48 % | 31 | 2 648.75 |
| **PyTorch GRU (Fixe Sans GARCH)** | 71 669.47 | -28.33 % | -16.14 % | 25.87 % | -0.549 | -49.62 % | 2.40 % | 35 | 3 225.19 |
| **Random Forest + GARCH (B01)** | 70 860.51 | -29.14 % | -16.64 % | 26.31 % | -0.558 | -51.30 % | 2.47 % | 36 | 2 714.81 |
| **PyTorch GRU + GARCH (B01)** | 69 901.24 | -30.10 % | -17.24 % | **25.67 %** | -0.606 | **-49.42 %** | **2.37 %** | 45 | 3 631.04 |
| **Buy & Hold QQQ (Actif cible)** | 69 515.85 | -30.48 % | -17.48 % | 27.12 % | -0.571 | -52.96 % | 2.55 % | 1 | 100.00 |
| **Logistic L2 (Fixe Sans GARCH)** | 58 532.80 | -41.47 % | -24.64 % | 24.83 % | -1.013 | -56.19 % | 2.37 % | 115 | 9 233.38 |
| **Logistic L2 + GARCH (B01)** | 57 440.01 | -42.56 % | -25.39 % | 24.63 % | -1.063 | -55.83 % | 2.28 % | 117 | 8 918.55 |

---

### 3.2 Test de Sensibilité à Coûts Doublés (0,20 % par côté)

| Stratégie (Coûts 2×) | Capital Final ($) | Rend. Ann. | Sharpe | Max Drawdown | Frais Totaux ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest + GARCH (2× Coûts)** | 68 550.86 | -18.08 % | -0.624 | -52.08 % | 5 350.51 |
| **PyTorch GRU + GARCH (2× Coûts)** | 67 080.25 | -19.02 % | -0.691 | -50.72 % | 7 129.51 |
| **Logistic L2 + GARCH (2× Coûts)** | 51 191.24 | -29.80 % | -1.305 | -59.45 % | **16 983.06** |

---

### 3.3 Expérience Distinctive B01 : Régime Calme vs Régime Agité (`PyTorch_GRU`)

Le découpage des régimes est effectué **sans fuite temporelle** via la médiane expansive de `vol_20` connue à la date $t$ :

| Régime de Marché | Stratégie | Séances | Exposition Moy. | Rend. Ann. | Vol. Ann. | Sharpe | Pire Jour |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faible Volatilité (Calme)** | Sizing Fixe (Sans GARCH) | 222 | 78.4 % | -17.10 % | 27.08 % | -0.554 | -9.96 % |
| **Faible Volatilité (Calme)** | Sizing Dynamique (Avec GARCH) | 222 | 78.4 % | -17.10 % | 27.08 % | -0.554 | -9.96 % |
| **Forte Volatilité (Agité)** | Sizing Fixe (Sans GARCH) | 255 | 95.3 % | -15.29 % | 24.82 % | -0.544 | -9.08 % |
| **Forte Volatilité (Agité)** | Sizing Dynamique (Avec GARCH) | 255 | 94.1 % | -17.36 % | **24.44 %** | -0.657 | -9.08 % |

---

## 4. Analyse Critique et Enseignements Scientifiques (Honnêteté Méthodologique)

1. **Contexte baissier sévère sur QQQ en 2025–2026 :**  
   Sur la période de Test Gelé, l'actif QQQ lui-même subit une baisse de **$-30{,}48\%$** (Max Drawdown $-52{,}96\%$), alors que le benchmark SPY progresse de $+12{,}45\%$. Dans un marché fortement baissier sans vente à découvert possible, **le maintien en 100 % Cash** reste la meilleure protection absolue ($100\,000\text{ \$}$, $0\%$ drawdown).
2. **Impact du Turnover et des Frais (Pourquoi `Logistic_L2_Ridge` échoue en trading réel) :**  
   Bien que `Logistic_L2_Ridge` ait été #1 statistiquement sur la Validation au D05, son signal oscille fréquemment (115–117 ordres, turnover $> 6000\%$), générant **8 919 \$ à 9 233 \$ de frais** (et **16 983 \$** à coûts doublés), ce qui détruit le capital. À l'inverse, **`Random_Forest`** (31 ordres) et **`PyTorch_GRU`** (35 ordres) battent `Buy & Hold QQQ` en capital final, réduisent le Drawdown Maximal (`-49,42 %` pour `PyTorch_GRU + GARCH` vs `-52,96 %` pour QQQ) et abaissent la VaR du portefeuille (`2,37 %` vs `2,55 %`).
3. **Effet du filtre GARCH(1,1) (Réponse honnête à la question B01) :**  
   * **Côté positif :** L'intégration GARCH réduit systématiquement la **volatilité annualisée** (`25,67 %` vs `27,12 %` pour QQQ), le **Max Drawdown** (`-49,42 %` vs `-52,96 %`) et la **VaR 95% du portefeuille** (`2,37 %` vs `2,55 %`).
   * **Limite identifiée :** Parce que le seuil $\sigma_{\text{cible}} = 2{,}00\%$ calibré sur la Validation (période haussière) était supérieur à la volatilité moyenne GARCH ($1{,}76\%$), le *Volatility Targeting* n'a réduit l'exposition que marginalement ($95{,}3\% \rightarrow 94{,}1\%$ en régime agité), tout en augmentant légèrement le nombre d'ordres (et donc les frais). Une cible plus conservatrice (ex. $\sigma_{\text{cible}} = 1{,}2\%$) ou un seuil d'achat plus sélectif en D07/D08 renforcerait le repli en Cash.

---

## 5. Visualisation d'Audit

![D06 — Backtesting & Stratégie Quantitative](figures/D06_backtest_comparatif.png)

---

## 6. Fichiers Livrés pour D06

* [`src/strategy.py`](../src/strategy.py) : Règles écrites de décision, calibration sur Validation et *position sizing* GARCH.
* [`src/backtest.py`](../src/backtest.py) : Moteur d'ordres simulés, frais/glissement, sensibilité 2×, régimes B01.
* [`data/processed/trade_journal.csv`](../data/processed/trade_journal.csv) : Journal exportable complet de **198 ordres simulés** avec dates, motifs et capital.
* [`reports/figures/D06_backtest_comparatif.png`](figures/D06_backtest_comparatif.png) : Graphique d'audit à 4 panneaux.
