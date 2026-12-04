"""
D07 / D08 - Moteur de Paper Trading (Simulation sur nouvelles seances reelles)
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Conformite au cahier des charges :
  - Mode DEMO sans reseau utilisant les fichiers geles locaux.
  - Mode Live optionnel (telechargement des dernieres seances via yfinance + audit).
  - Chaque seance produit : date, signal, ordre fictif eventuel, exposition cible,
    etat du portefeuille (Cash + Position) et raison explicite de la decision.
  - Journal exportable au format CSV (data/processed/paper_trading_journal.csv).
  - Aucun argent reel, aucun secret expose.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strategy import generate_strategy_weights

FEATURES_PATH = os.path.join("data", "processed", "features.csv")
GARCH_PATH    = os.path.join("data", "processed", "garch_volatility.csv")
ML_PREDS_PATH = os.path.join("data", "processed", "ml_predictions.csv")
PAPER_LOG_PATH = os.path.join("data", "processed", "paper_trading_journal.csv")

INITIAL_PAPER_CAPITAL = 100_000.0
COST_PER_SIDE         = 0.0010  # 0.05% frais + 0.05% glissement


def run_paper_trading_simulation(
    model_name: str = "PyTorch_GRU",
    n_sessions: int = 10,
    use_risk_filter: bool = True,
    theta_buy: float = 0.49,
    sigma_target: float = 0.0200,
    var_limit: float = 0.0450,
    initial_capital: float = INITIAL_PAPER_CAPITAL,
    export_csv: bool = True,
) -> tuple:
    """
    Simule le Paper Trading sur les `n_sessions` dernieres seances observees
    (apres le gel des modeles) en mode DEMO reproductible.

    Retourne :
      (journal_df, summary_dict)
    """
    feat_df  = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    garch_df = pd.read_csv(GARCH_PATH, index_col=0, parse_dates=True)
    ml_df    = pd.read_csv(ML_PREDS_PATH, index_col=0, parse_dates=True)

    merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
    merged = merged.join(feat_df[["close_qqq", "vol_20"]], how="inner")
    test_df = merged[merged["split"] == "test"].copy()

    n_sessions = max(5, min(int(n_sessions), len(test_df)))
    paper_df = test_df.iloc[-n_sessions:].copy()

    prob_col = f"prob_{model_name}"
    if prob_col not in paper_df.columns:
        raise ValueError(f"Modele '{model_name}' introuvable dans ml_predictions.csv.")

    sig_df = generate_strategy_weights(
        paper_df,
        prob_col=prob_col,
        use_risk_filter=use_risk_filter,
        theta_buy=theta_buy,
        sigma_target=sigma_target,
        var_limit=var_limit,
    )

    capital = float(initial_capital)
    prev_w = 0.0
    rows = []

    for i in range(len(paper_df)):
        dt = paper_df.index[i]
        close_px = float(paper_df["close_qqq"].iloc[i])
        r_next = float(np.exp(paper_df["r_actual"].iloc[i]) - 1.0)
        p_up = float(paper_df[prob_col].iloc[i])
        sig_garch = float(paper_df["sigma_pred"].iloc[i])
        v95 = float(paper_df["var_95"].iloc[i])

        target_w = float(sig_df["weight"].iloc[i])
        dw = abs(target_w - prev_w)
        fee = capital * dw * COST_PER_SIDE
        cap_after_fee = capital - fee

        if abs(target_w - prev_w) < 1e-4:
            ordre = "AUCUN ORDRE (Maintien)" if target_w > 0 else "AUCUN ORDRE (Cash)"
        elif target_w > prev_w:
            ordre = f"ACHAT (+{(target_w - prev_w)*100:.1f}%)"
        else:
            ordre = f"VENTE ({(target_w - prev_w)*100:.1f}%)"

        new_capital = cap_after_fee * (1.0 + target_w * r_next)
        invested_usd = new_capital * target_w
        cash_usd = new_capital * (1.0 - target_w)
        pnl_day = new_capital - capital

        rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Prix_QQQ_$": round(close_px, 2),
            "Prob_Hausse": round(p_up, 4),
            "Vol_GARCH_%": round(sig_garch * 100, 2),
            "VaR_95_%": round(v95 * 100, 2),
            "Signal": sig_df["signal_label"].iloc[i],
            "Ordre_Fictif": ordre,
            "Exposition_Cible_%": round(target_w * 100, 1),
            "Position_QQQ_$": round(invested_usd, 2),
            "Liquidites_Cash_$": round(cash_usd, 2),
            "Frais_Simules_$": round(fee, 2),
            "PnL_Seance_$": round(pnl_day, 2),
            "Capital_Total_$": round(new_capital, 2),
            "Raison_Decision": sig_df["reason"].iloc[i],
        })

        capital = new_capital
        prev_w = target_w

    journal_df = pd.DataFrame(rows)
    if export_csv:
        journal_df.to_csv(PAPER_LOG_PATH, index=False)

    summary = {
        "nb_seances": len(journal_df),
        "capital_initial": initial_capital,
        "capital_final": float(capital),
        "pnl_total": float(capital - initial_capital),
        "rendement_%": float((capital / initial_capital - 1.0) * 100.0),
        "frais_totaux": float(journal_df["Frais_Simules_$"].sum()),
        "derniere_exposition_%": float(prev_w * 100.0),
        "export_path": PAPER_LOG_PATH,
    }
    return journal_df, summary
