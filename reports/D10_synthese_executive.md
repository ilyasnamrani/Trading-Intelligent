# Synthèse Exécutive (1 Page) — QUANT LAB : Variante B01 (QQQ vs SPY)
**Projet Intégrateur : Trading Intelligent | Université Mohammed V, Rabat (FS)**  
**Binôme :** Namrani Ilyas & Atattou Youssef | **Encadrant :** Pr. Tawfik Masrour | **Décembre 2026**

---

## Problématique Scientifique (Variante B01)
> *« Les modèles anticipant le risque améliorent-ils les décisions de trading sur un ETF technologique volatil (QQQ — Nasdaq-100) ? »*

## 1. Que prévoyons-nous ?
Nous modélisons séparément deux composantes complémentaires des rendements logarithmiques quotidiens de **QQQ** sous découpage temporel étanche (**Train 2018–2022**, **Validation 2023–2024**, **Test Gelé 2025–2026**) :
* **La moyenne conditionnelle (direction à $t+1$) :**
  * En économétrie (**D03**), `SARIMAX(1,0,0)×(0,0,0)₀` conditionné par le benchmark retardé `r_spy_lag1` obtient un *Hit Ratio* de **52,78 %** en Validation et **50,31 %** sur Test (résidus validés bruit blanc par Ljung-Box, $p = 0{,}483$).
  * En Machine Learning et Deep Learning (**D05**, 17 modèles comparés), **`Logistic_L2_Ridge`** remporte la Validation (**52,87 %**, Macro-F1 **45,14 %**), tandis que l'architecture séquentielle **`PyTorch_GRU`** (fenêtre de 10 jours) termine **1ère sur le Test Gelé (50,73 %)** devant `Random_Forest` (**50,52 %**) et la `Baseline_Majoritaire` (**50,31 %**).
* **Le risque conditionnel (volatilité $\hat{\sigma}_{t+1}$ et pertes extrêmes — D04) :**
  * Le test de McLeod-Li (Ljung-Box sur $r_t^2$, 20 retards) confirme la mémoire de variance (**$p = 0{,}0427 < 0{,}05$**).
  * Un modèle **GARCH(1,1) Student-t** ($\nu = 4{,}04$, persistance $\alpha + \beta = 0{,}9891$) surclasse la loi Normale au BIC (`4872.91` vs `5113.17`). La **VaR 99 %** est formellement validée par le test de Kupiec ($p = 0{,}7512$, `0,90 %` de dépassements observés vs `1,00 %` nominal).

## 2. Comment décidons-nous ?
À la clôture $t$, notre moteur ([`src/strategy.py`](../src/strategy.py)) applique une règle explicite **Long / Cash** ($w_t \in [0\%, 100\%]$, sans short ni levier), exécutée à l'ouverture $t+1$ avec **0,10 % de coûts par côté** (et testée à **0,20 %**) :
1. Si $P(r_{t+1} > 0) \le \theta_{\text{achat}}$ (calibré sur Validation) $\rightarrow$ **Cash ($w_t = 0\%$)**.
2. Si $\text{VaR}_{95, t+1} > 4{,}50\%$ $\rightarrow$ **Coupe-circuit Cash ($w_t = 0\%$)**.
3. Sinon, *Volatility Targeting* GARCH : $w_t = \min(1{,}0,\ \sigma_{\text{cible}} / \hat{\sigma}_{t+1})$.

## 3. Comment prouvons-nous que la méthode tient ses promesses sans utiliser le futur ?
* **Zéro fuite temporelle :** `StandardScaler` ajusté uniquement sur le Train ; hyperparamètres et seuils de stratégie calibrés uniquement sur la Validation ; cible `target` strictement décalée à $t+1$ ; régimes calme/agité découpés par médiane expansive historique.
* **Résultats sur le Test Gelé (2025–2026, QQQ à $-30{,}48\%$ et SPY à $+12{,}45\%$) :**
  * `Random_Forest` (**72 360 \$**) et `PyTorch_GRU` (**71 669 \$**) battent `Buy & Hold QQQ` (**69 516 \$**).
  * L'ajout du module GARCH réduit la volatilité (`25,67 %` vs `27,12 %`), le Max Drawdown (`-49,42 %` vs `-52,96 %`) et la VaR portefeuille (`2,37 %` vs `2,55 %`).
  * Le contre-exemple `Logistic_L2_Ridge` (117 ordres, `8 919 $` de frais, `57 440 $`) démontre qu'un fort score statistique en Validation ne suffit pas sans maîtrise du *turnover*.
* **Validation opérationnelle & Reproductibilité :** Application Streamlit complète à 6 espaces ([`app.py`](../app.py)), **10 séances de Paper Trading** documentées (`+4,98 %`, `104 977,58 $`), et **7/7 tests automatisés réussis** sans secret exposé.
