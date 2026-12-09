"""
D06 - Module de Strategie de Trading (Regles Explicites & Position Sizing GARCH)
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Regle decisionnelle ecrite (sans magie, sans fuite temporelle) :
----------------------------------------------------------------
A la cloture de la seance t (sur des informations connues <= t), la strategie
determine le poids cible w_t in [0.0, 1.0] du capital investi dans QQQ pour
une execution a l'ouverture de t+1 :

  1. Signal directionnel (D05) :
     - Si P(r_{t+1} > 0) <= theta_achat :
       Pas d'avantage attendu suffisant pour couvrir les frais (0.10% par cote).
       -> w_t = 0.0 (Maintien ou retour en Cash / USD).

  2. Gestion du Risque GARCH & VaR (D04 - Coeur de la variante B01) :
     - Mode "Fixe" (sans filtre de risque) :
       w_t = 1.0 des que le signal est positif.
     - Mode "Dynamique GARCH + VaR" (avec anticipation du risque) :
       (a) Coupe-circuit VaR : Si VaR_95%(t+1) > var_limit -> w_t = 0.0 (Repli Cash).
       (b) Volatility Targeting : w_t = clip(sigma_cible / sigma_pred(t+1), 0.0, 1.0).
           Plus la volatilite GARCH prevue est elevee, plus l'exposition est reduite.

Contraintes strictes du cahier des charges :
  - Long / Cash uniquement : 0.0 <= w_t <= 1.0
  - Aucun emprunt (levier max = 1.0), aucune vente a decouvert (short = interdit)
  - Calibration des seuils (theta_achat, sigma_cible, var_limit) uniquement sur Validation.
"""

import numpy as np
import pandas as pd


def _apply_risk_sizing(signal_desc: str, use_risk_filter: bool, sig: float, v95: float,
                       sigma_target: float, var_limit: float) -> tuple:
    """Applique le sizing fixe (100%) ou dynamique (coupe-circuit VaR + GARCH Volatility Targeting)."""
    if not use_risk_filter:
        return 1.0, "LONG_100%", f"{signal_desc} | Sizing fixe 100%"
    if v95 > var_limit:
        return 0.0, "CASH_VAR", f"Coupe-circuit VaR95 ({v95*100:.2f}% > {var_limit*100:.2f}%) -> Cash"
    w = float(np.clip(sigma_target / max(sig, 1e-6), 0.0, 1.0))
    return w, "LONG_GARCH", f"{signal_desc} & Risque OK (sigma={sig*100:.2f}%) -> Exposition {w*100:.1f}%"


def generate_strategy_weights(
    df: pd.DataFrame,
    prob_col: str,
    use_risk_filter: bool = True,
    theta_buy: float = 0.50,
    sigma_target: float = 0.0175,
    var_limit: float = 0.045,
) -> pd.DataFrame:
    """
    Genere les signaux dates, poids cibles w_t in [0, 1] et motifs explicites
    a partir d'une probabilite de hausse P(r_{t+1} > 0).
    """
    probs = df[prob_col].values
    sigmas = df["sigma_pred"].values
    vars_95 = df["var_95"].values

    weights = np.zeros(len(df), dtype=float)
    labels = []
    reasons = []

    for i in range(len(df)):
        p = float(probs[i])
        sig = float(sigmas[i])
        v95 = float(vars_95[i])

        if p <= theta_buy:
            w, lbl, rsn = 0.0, "CASH", f"Probabilite insuffisante ({p:.3f} <= {theta_buy:.2f}) -> Cash"
        else:
            w, lbl, rsn = _apply_risk_sizing(
                f"Signal ({p:.3f} > {theta_buy:.2f})",
                use_risk_filter, sig, v95, sigma_target, var_limit
            )

        weights[i] = w
        labels.append(lbl)
        reasons.append(rsn)

    out = pd.DataFrame(index=df.index)
    out["weight"] = np.clip(weights, 0.0, 1.0)
    out["signal_label"] = labels
    out["reason"] = reasons
    return out


def generate_regression_strategy_weights(
    df: pd.DataFrame,
    pred_col: str,
    use_risk_filter: bool = True,
    min_expected_ret: float = 0.0002,
    sigma_target: float = 0.0175,
    var_limit: float = 0.045,
) -> pd.DataFrame:
    """
    Genere les signaux dates, poids cibles w_t in [0, 1] et motifs explicites
    a partir d'un modele non-classifiant (rendement continu predit r_hat_{t+1}).
    """
    preds = df[pred_col].values
    sigmas = df["sigma_pred"].values
    vars_95 = df["var_95"].values

    weights = np.zeros(len(df), dtype=float)
    labels = []
    reasons = []

    for i in range(len(df)):
        r_hat = float(preds[i])
        sig = float(sigmas[i])
        v95 = float(vars_95[i])

        if r_hat <= min_expected_ret:
            w, lbl, rsn = (
                0.0,
                "CASH",
                f"Rendement prevu insuffisant ({r_hat*100:+.3f}% <= {min_expected_ret*100:.3f}%) -> Cash",
            )
        else:
            w, lbl, rsn = _apply_risk_sizing(
                f"Rendement prevu ({r_hat*100:+.3f}% > {min_expected_ret*100:.3f}%)",
                use_risk_filter, sig, v95, sigma_target, var_limit
            )

        weights[i] = w
        labels.append(lbl)
        reasons.append(rsn)

    out = pd.DataFrame(index=df.index)
    out["weight"] = np.clip(weights, 0.0, 1.0)
    out["signal_label"] = labels
    out["reason"] = reasons
    return out


def calibrate_strategy_on_validation(
    val_df: pd.DataFrame,
    prob_col: str,
    cost_per_side: float = 0.001,
) -> dict:
    """
    Calibre les hyperparametres de la strategie (theta_buy, sigma_target)
    STRICTEMENT sur l'echantillon de Validation (2023-2024) en maximisant
    le Ratio de Sharpe net de frais.
    """
    best_sharpe = -np.inf
    best_params = {"theta_buy": 0.50, "sigma_target": 0.0175, "var_limit": 0.045}

    r_next = val_df["r_actual"].values

    for theta in [0.49, 0.50, 0.51, 0.52]:
        for sig_tgt in [0.0150, 0.0175, 0.0200]:
            sig_df = generate_strategy_weights(
                val_df, prob_col=prob_col, use_risk_filter=True,
                theta_buy=theta, sigma_target=sig_tgt, var_limit=0.045
            )
            w = sig_df["weight"].values
            dw = np.abs(np.diff(np.concatenate([[0.0], w])))
            # Rendement log -> rendement simple pour le portefeuille
            r_simple = np.exp(r_next) - 1.0
            port_ret = w * r_simple - dw * cost_per_side
            std = port_ret.std()
            sharpe = (port_ret.mean() / std * np.sqrt(252)) if std > 1e-9 else -10.0
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = {
                    "theta_buy": theta,
                    "sigma_target": sig_tgt,
                    "var_limit": 0.045,
                }

    return best_params
