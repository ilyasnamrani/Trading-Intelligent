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
| **D06 — Stratégie & Backtesting** | Validé | [Consulter le rapport D06](reports/D06_backtest.md) |
| **D07 — Application Web (Streamlit)** | Validé | [Code `app.py`](app.py) |
| **D08 — Paper Trading (10 séances)** | Validé | [Consulter le rapport D08](reports/D08_paper_trading.md) |
| **D09 — Reproductibilité & Tests** | Validé | [Consulter le rapport D09](reports/D09_reproductibilite.md) |
| **D10 — Rapport Final & Soutenance** | Validé | [Rapport Final](reports/D10_rapport_final.md) · [Synthèse 1 page](reports/D10_synthese_executive.md) · [Slides & Démo](reports/D10_presentation_slides.md) |

---

# Livrable Actuel : D07 — Application Web Interactive (Streamlit)

## 1. Lancement Rapide

```bash
pip install -r requirements.txt
streamlit run app.py
```

* Un **Mode DEMO hors-ligne** (activé par défaut dans la barre latérale) permet à l'enseignant de reproduire l'intégralité du parcours sans connexion réseau à partir des snapshots locaux gelés.

---

## 2. Les 6 Espaces Fonctionnels Obligatoires ([`app.py`](app.py))

| Espace | Fonctions visibles et vérifiables | Modules connectés |
| :--- | :--- | :--- |
| **01 — Market Data** | Sélection QQQ/SPY ou **dépôt de données personnalisées (CSV/Excel)** en Mode Expert, audit & nettoyage (`ingest_and_audit()`), prix/volume/rendements, journal d'audit JSON. | [`src/data.py`](src/data.py), [`src/custom_data.py`](src/custom_data.py) |
| **02 — Model Laboratory** | Économétrie (`ARIMA`/`SARIMAX`), **Classification** (12 ML + 4 PyTorch DL), **Régression sur rendement continu** (10 ML + 4 PyTorch DL), **Ré-entraînement périodique Walk-Forward** (21 séances), prévisions datées. | [`src/models/econometric.py`](src/models/econometric.py), [`src/models/ml_models.py`](src/models/ml_models.py), [`src/retraining.py`](src/retraining.py) |
| **03 — Risk Management** | Volatilité conditionnelle GARCH(1,1) Student-t, VaR 95%/99%, Expected Shortfall, test Kupiec (p=0.751). | [`src/risk.py`](src/risk.py) |
| **04 — Trading Strategy** | Règle explicite écrite (Classification ou Régression), champions dédiés, réglage interactif des seuils, signal daté et motif, option Cash. | [`src/strategy.py`](src/strategy.py) |
| **05 — Backtesting** | Simulation 100 000 $, coûts 0.10% ou 0.20%, courbes vs Buy & Hold, régimes calme vs agité (B01), export CSV. | [`src/backtest.py`](src/backtest.py) |
| **06 — Paper Trading** | Simulation sur 5 à 30 séances récentes (DEMO, Live ou données perso), champions Classification/Régression, suivi de ré-entraînement, export CSV. | [`src/paper.py`](src/paper.py) |

---

## 3. Les 3 Modes Utilisateurs ([`src/ui_modes.py`](src/ui_modes.py))

* **🌱 Mode Débutant :** Interface sans jargon financier (profils *Prudent / Équilibré / Dynamique*, météo du marché, montants concrets en `$`, tableau simplifié et glossaire).
* **🧭 Mode Intermédiaire :** Accès aux 6 espaces avec encadrés pédagogiques expliquant les métriques (`Hit Ratio`, `RMSE`, `GARCH`, `VaR`, `ES`, `Sharpe`, `Max Drawdown`).
* **🔬 Mode Expert :** Dépôt de données personnalisées (`CSV/Excel`), mapping de colonnes, variables explicatives additionnelles et contrôle complet des paramètres.
