# D09 — Reproductibilité, Tests Automatisés & Guide Utilisateur
## Projet : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Date :** Décembre 2026  

---

## 1. Installation Reproductible

```bash
# 1. Cloner le dépôt et se placer dans le dossier du projet
cd "Tranding Intelligent"

# 2. (Optionnel) Créer un environnement virtuel Python 3.11+
python -m venv .venv
.venv\Scripts\activate   # Sous Windows

# 3. Installer toutes les dépendances figées
pip install -r requirements.txt
```

---

## 2. Paramètres Gelés, Seeds & Sécurité

* **Configuration gelée :** [`configs/frozen_config.json`](../configs/frozen_config.json) fige les fenêtres temporelles (Train 2018–2022, Validation 2023–2024, Test 2025–2026), les frais (`0.10%` nominal / `0.20%` doublé), le capital (`100 000 USD`) et la graine aléatoire (`SEED = 42` pour `numpy`, `random` et `PyTorch`).
* **Sécurité :** Aucune clé API ni secret n'est présent dans le dépôt ; `.env` est exclu par [`.gitignore`](../.gitignore) et un modèle vide [`.env.example`](../.env.example) est fourni.

---

## 3. Commandes de Lancement (Parcours Complet)

1. **Lancer l'application Web Streamlit (Mode DEMO hors-ligne inclus) :**
   ```bash
   python -m streamlit run app.py
   ```
2. **Reproduire individuellement chaque étape du pipeline :**
   * `python src/data.py` — Ingestion, audit automatique & features (D02)
   * `python src/models/econometric.py` — Économétrie ARIMA / SARIMAX (D03)
   * `python src/risk.py` — Module GARCH(1,1) Student-t, VaR & Kupiec (D04)
   * `python src/models/ml_models.py` — Benchmark 12 ML + 4 PyTorch DL (D05)
   * `python src/backtest.py` — Stratégie, backtest 100 000 $ & régimes B01 (D06)

---

## 4. Tests Automatisés (`tests/`)

La suite de tests couvre :
* [`tests/test_backtest.py`](../tests/test_backtest.py) : bornes d'exposition Long/Cash `[0%, 100%]`, coupe-circuit VaR, exactitude des frais (`0.05%` + `0.05%`).
* [`tests/test_pipeline_e2e.py`](../tests/test_pipeline_e2e.py) : intégrité des données sans NaN, absence de *lookahead* (`target[t] == r_qqq[t+1]`), positivité GARCH et hiérarchie `VaR 99% > VaR 95%`, bornes des probabilités ML/DL, Paper Trading $\ge 5$ séances, et absence de `.env`.

Exécution :
```bash
python -m pytest tests/ -v
```
