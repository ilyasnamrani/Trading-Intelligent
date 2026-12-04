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
| **D05 — Machine Learning & Deep Learning** | Validé | [Consulter le rapport D05](reports/D05_ml_dl.md) |
| **D06 — Stratégie & Backtesting** | **Actuel (ci-dessous)** | *Affiché sur cette page* |
| **D07 — Application Web (Streamlit)** |  À venir | Code `app.py` |
| **D08 — Paper Trading (5 séances)** |  À venir | `reports/D08_paper_trading.md` |
| **D09 — Reproductibilité & Tests** |  À venir | `tests/` & `pytest` |
| **D10 — Rapport Final & Soutenance** |  À venir | `reports/final_report.pdf` |

---

# Livrable Actuel : D06 — Stratégie de Trading & Backtesting

## 1. Objectif du Livrable D06

Le livrable D06 connecte l'ensemble de la chaîne (**D02** données propres, **D04** risque GARCH/VaR, **D05** signaux ML/PyTorch) dans un **moteur d'ordres simulés réaliste** afin de répondre directement à la question scientifique de la variante **B01** :
> *« Les modèles anticipant le risque (GARCH / VaR) améliorent-ils les décisions sur un ETF technologique volatil (QQQ) ? »*

---

## 2. Règles Décisionnelles & Protocole Strict

* **Horodatage :** Signal décidé après clôture `t` (infos `<= t`), **exécuté à l'ouverture `t+1`**.
* **Capital & Exposition :** Capital initial **100 000 USD** ; **Long / Cash uniquement** (`0% <= w_t <= 100%`, aucun short, aucun levier).
* **Frais & Glissement :** `0.05%` frais + `0.05%` slippage = **`0.10%` par côté** (+ test de sensibilité à **coûts doublés : `0.20%` par côté**).
* **Calibration stricte sur Validation (2023–2024) :** Seuils `theta_buy` et `sigma_target = 2.00%` calibrés sur Validation, puis testés à l'aveugle sur le Test Gelé (2025–2026).

---

## 3. Résultats du Backtest sur le Test Gelé (2025–2026, 477 séances)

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

### Enseignements Clés
1. **`Random_Forest` et `PyTorch_GRU` surpassent `Buy & Hold QQQ`** en capital final, volatilité et Max Drawdown sur un marché QQQ en baisse de `-30.48%`.
2. **Impact du Turnover :** `Logistic_L2_Ridge` (champion D05) génère 117 ordres et **8 919 $ de frais** (16 983 $ à coûts doublés), prouvant que la précision statistique ne suffit pas sans maîtrise du turnover.
3. **Apport du filtre GARCH :** Réduit systématiquement la volatilité annualisée (`25.67%` vs `27.12%`), le Max Drawdown (`-49.42%` vs `-52.96%`) et la VaR du portefeuille (`2.37%` vs `2.55%`).

---

## 4. Visualisation d'Audit

![D06 — Backtesting & Stratégie Quantitative](reports/figures/D06_backtest_comparatif.png)

> **Rapport complet (incluant sensibilité 2× et expérience régimes B01) :** [Consulter le rapport D06](reports/D06_backtest.md) | **Stratégie :** [`src/strategy.py`](src/strategy.py) | **Moteur :** [`src/backtest.py`](src/backtest.py) | **Journal :** [`data/processed/trade_journal.csv`](data/processed/trade_journal.csv)
