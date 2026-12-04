# D08 — Paper Trading (Simulation sur Nouvelles Séances)
## Projet : Trading Intelligent | Variante B01 · QQQ (Nasdaq-100) vs SPY (Benchmark)

> **Auteurs :** Namrani Ilyas & Atattou Youssef  
> **Responsable pédagogique :** Pr. Tawfik Masrour  
> **Département d'Informatique — Faculté des Sciences — Université Mohammed V, Rabat**  
> **Date :** Décembre 2026  

---

## 1. Objectif et Cadre Réglementaire du D08

Le livrable D08 valide le comportement de la chaîne complète de décision sur **10 séances de marché récentes** (supérieur au minimum de **5 séances** exigé par le cahier des charges), après le **gel complet** des modèles (D03, D04, D05) et des règles de stratégie (D06).

* **Moteur utilisé :** [`src/paper.py`](../src/paper.py) (également accessible dans l'espace `06 — Paper Trading` de [`app.py`](../app.py)).
* **Mode exécuté :** Mode DEMO reproductible hors-ligne sur les 10 dernières séances du jeu de test observées (`2026-10-16` au `2026-10-29`).
* **Sécurité :** Capital virtuel de **100 000 USD** ; aucun compte de courtage réel, aucun versement d'argent, aucune clé API exposée.
* **Modèle gelé sélectionné :** **`PyTorch_GRU`** couplé au module de risque **GARCH(1,1) Student-t + VaR 95%** ($\theta_{\text{achat}} = 0{,}49$, $\sigma_{\text{cible}} = 2{,}00\%$, $\text{var\_limit} = 4{,}50\%$, frais $0{,}10\%$ par côté).

---

## 2. Journal Détaillé des 10 Séances Documentées

Extrait exact du fichier exporté [`data/processed/paper_trading_journal.csv`](../data/processed/paper_trading_journal.csv) :

| Date | Prix QQQ ($) | Prob. Hausse (`PyTorch_GRU`) | Vol. GARCH | VaR 95% | Signal | Ordre Fictif | Expo. Cible | Frais ($) | P&L Séance ($) | Capital Total ($) |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **2026-10-16** | 269.15 | 0.5137 | 1.79 % | 3.71 % | `LONG_GARCH` | **ACHAT (+100.0%)** | 100.0 % | 100.00 | -348.68 | 99 651.32 |
| **2026-10-19** | 268.48 | 0.5135 | 1.76 % | 3.66 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +1 258.26 | 100 909.58 |
| **2026-10-20** | 271.87 | 0.5133 | 1.74 % | 3.60 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +170.74 | 101 080.32 |
| **2026-10-21** | 272.33 | 0.5075 | 1.74 % | 3.62 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +1 673.97 | 102 754.29 |
| **2026-10-22** | 276.84 | 0.5174 | 1.73 % | 3.59 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | -486.23 | 102 268.05 |
| **2026-10-23** | 275.53 | 0.5240 | 1.75 % | 3.63 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | -1 484.67 | 100 783.38 |
| **2026-10-26** | 271.53 | 0.5205 | 1.74 % | 3.60 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +2 067.41 | 102 850.79 |
| **2026-10-27** | 277.10 | 0.5096 | 1.75 % | 3.63 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | -96.50 | 102 754.29 |
| **2026-10-28** | 276.84 | 0.5110 | 1.76 % | 3.66 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +378.59 | 103 132.88 |
| **2026-10-29** | 277.86 | 0.5044 | 1.73 % | 3.60 % | `LONG_GARCH` | AUCUN ORDRE (Maintien) | 100.0 % | 0.00 | +1 844.71 | **104 977.58** |

---

## 3. Bilan du Portefeuille & Conformité aux Règles

* **Nombre de séances documentées :** **10 séances** ($\ge 5$ exigées).
* **Capital Initial :** 100 000.00 USD
* **Capital Final :** **104 977.58 USD** (**+4 977.58 USD**, soit **+4.98 %** sur la fenêtre).
* **Frais totaux simulés :** **100.00 USD** (1 seul ordre d'entrée à l'ouverture de la séance 1, puis maintien discipliné sans sur-trading).
* **Cohérence des règles :**
  * À chaque séance, la probabilité de hausse (`0.5044` à `0.5240`) est supérieure à $\theta_{\text{achat}} = 0{,}49$.
  * La volatilité GARCH (`1.73%` à `1.79%`) reste inférieure à $\sigma_{\text{cible}} = 2{,}00\%$ et la VaR 95% (`3.59%` à `3.71%`) reste sous le coupe-circuit (`4.50%`), justifiant le maintien à 100 % sans aucune transaction inutile.

---

## 4. Preuves Exportées

* [`src/paper.py`](../src/paper.py) : Moteur de simulation de Paper Trading.
* [`data/processed/paper_trading_journal.csv`](../data/processed/paper_trading_journal.csv) : Journal CSV complet des 10 séances avec motifs explicites.
