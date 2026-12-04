# Support de Présentation & Scénario de Démo Live (D10)
## QUANT LAB — Variante B01 : QQQ (Nasdaq-100) vs SPY

---

## 1. Structure des Slides (10–12 minutes de présentation)

| Slide | Titre | Contenu clé à dire à l'oral |
| :---: | :--- | :--- |
| **1** | **Page de garde & Contexte** | Binôme (Namrani Ilyas & Atattou Youssef), Variante **B01 (QQQ vs SPY)**, question scientifique : *« Les modèles anticipant le risque améliorent-ils les décisions sur un ETF technologique volatil ? »* |
| **2** | **Architecture & Règles strictes (D01–D02)** | 100 000 \$, Long/Cash uniquement, décision à $t$ $\rightarrow$ exécution à $t+1$, splits étanches (Train 2018–2022, Val 2023–2024, Test Gelé 2025–2026), audit automatique `ingest_and_audit()`. |
| **3** | **Économétrie de la moyenne (D03)** | ADF ($d=0$), `ARIMA(1,0,0)` au BIC (-6704.04), rejet de SARIMA ($s=5$, $s=21$, ANOVA $p=0{,}214$), `SARIMAX(1,0,0)×(0,0,0)₀` + `r_spy_lag1` (52.78 % Val / 50.31 % Test, Ljung-Box $p=0{,}483$). |
| **4** | **Module de Risque GARCH & VaR (D04)** | Effet ARCH prouvé par McLeod-Li ($p=0{,}0427$), **GARCH(1,1) Student-t** ($\nu=4{,}04$, BIC 4872.91 vs 5113.17 Normale), VaR 99% **validée par Kupiec** ($p=0{,}7512$). |
| **5** | **ML (12 Modèles) & PyTorch DL (4 Modèles) (D05)** | 11 features simultanées (dont `garch_vol` 3ème feature du RF). Validation : `Logistic_L2_Ridge` (52.87 %, Macro-F1 45.14 %), `PyTorch_GRU` (52.49 %). Test Gelé : **`PyTorch_GRU` #1 (50.73 %)** et `Random_Forest` #2 (50.52 %). |
| **6** | **Stratégie & Backtest (D06)** | Règle Long/Cash + coupe-circuit VaR + *Volatility Targeting*. Frais 0.10% & 0.20%. `Random_Forest` (72 360 \$) & `PyTorch_GRU` (71 669 \$) battent QQQ (69 516 \$) ; GARCH réduit la volatilité et le MaxDD ; contre-exemple `Logistic_L2` (117 ordres, 8 919 \$ de frais). |
| **7** | **Paper Trading & Reproductibilité (D08–D09)** | 10 séances simulées (`+4,98%`, `104 977,58 $`), `7/7` tests automatisés réussis, aucun secret exposé (`.env.example`). |
| **8** | **Limites & Conclusion (Réponse aux 3 questions)** | *Que prévoyons-nous ?* Direction + Volatilité Student-t. *Comment décidons-nous ?* Signal D05 filtré par risque D04. *Preuve sans futur ?* Splits gelés, tuning Validation seule, tests `pytest`. |

---

## 2. Scénario de Démonstration Live (`streamlit run app.py`) — 3 minutes

1. **Lancement :** `python -m streamlit run app.py` (montrer le **Mode DEMO hors-ligne** activé dans la barre latérale).
2. **`01 — Market Data` :** Cliquer sur **`Exécuter Audit & Nettoyage Contrôlé`** pour montrer l'audit qualité en direct et la trace JSON.
3. **`02 — Model Laboratory` & `03 — Risk Management` :** Montrer les graphiques comparatifs D03/D05 et la validation Kupiec de la VaR 99% (`p = 0.751`).
4. **`04 — Trading Strategy` :** Modifier le curseur `sigma_target` ou décocher le filtre GARCH pour montrer le recalcul immédiat de l'exposition cible et du motif écrit.
5. **`05 — Backtesting` :** Basculer entre `0.10%` et `0.20%` de frais pour illustrer la sensibilité aux coûts.
6. **`06 — Paper Trading` :** Afficher les 10 séances documentées et cliquer sur **`Exporter le Journal Paper Trading (CSV)`**.
