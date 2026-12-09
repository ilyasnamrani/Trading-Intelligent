"""
Tests de bout en bout et de reproductibilite (Livrable D09) :
  - Integrite des donnees D02 (aucun NaN, aucune fuite dans target)
  - Sorties D04 (volatilite GARCH > 0, VaR 99% >= VaR 95%)
  - Sorties D05 (probabilites dans [0, 1], Validation et Test presents)
  - Paper Trading D08 (>= 5 seances documentees, capital coherent)
  - Securite (aucun fichier .env ni cle API commite)
"""

import os
import sys
import json
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from paper import run_paper_trading_simulation


def test_features_integrity_and_no_leakage():
    df = pd.read_csv(os.path.join("data", "processed", "features.csv"), index_col=0, parse_dates=True)
    assert len(df) > 2000
    assert df.isnull().sum().sum() == 0
    # target[t] doit etre egal a r_qqq[t+1] (decalage strict sans fuite)
    assert abs(df["target"].iloc[0] - df["r_qqq"].iloc[1]) < 1e-12


def test_garch_risk_outputs():
    g = pd.read_csv(os.path.join("data", "processed", "garch_volatility.csv"), index_col=0, parse_dates=True)
    assert len(g) == 998
    assert (g["sigma_pred"] > 0).all()
    assert (g["var_99"] > g["var_95"]).all()
    assert (g["es_95"] > g["var_95"]).all()


def test_ml_predictions_splits_and_probs():
    ml = pd.read_csv(os.path.join("data", "processed", "ml_predictions.csv"), index_col=0, parse_dates=True)
    assert set(ml["split"].unique()) == {"val", "test"}
    for col in ["prob_Logistic_L2_Ridge", "prob_PyTorch_GRU", "prob_Random_Forest"]:
        assert col in ml.columns
        assert (ml[col] >= 0.0).all() and (ml[col] <= 1.0).all()


def test_ml_regression_predictions_and_metrics():
    reg_df = pd.read_csv(os.path.join("data", "processed", "ml_regression_predictions.csv"), index_col=0, parse_dates=True)
    assert set(reg_df["split"].unique()) == {"val", "test"}
    assert reg_df.isnull().sum().sum() == 0
    for col in ["pred_ret_Ridge_Regressor", "pred_ret_Random_Forest_Reg", "pred_ret_PyTorch_GRU_Reg"]:
        assert col in reg_df.columns

    reg_metrics = pd.read_csv(os.path.join("data", "processed", "d05_regression_metrics.csv"))
    assert set(reg_metrics["split"].unique()) == {"val", "test"}
    assert (reg_metrics["RMSE"] > 0).all()
    assert (reg_metrics["Hit_Ratio_%"] >= 0.0).all() and (reg_metrics["Hit_Ratio_%"] <= 100.0).all()


def test_paper_trading_minimum_sessions():
    journal, summary = run_paper_trading_simulation(n_sessions=10, export_csv=False)
    assert len(journal) >= 5
    assert summary["capital_final"] > 0
    assert (journal["Exposition_Cible_%"] >= 0.0).all()
    assert (journal["Exposition_Cible_%"] <= 100.0).all()

    journal_reg, summary_reg = run_paper_trading_simulation(
        model_name="PyTorch_LSTM_Reg", n_sessions=10, export_csv=False
    )
    assert len(journal_reg) >= 5
    assert "Rendement_Prevu_%" in journal_reg.columns
    assert summary_reg["capital_final"] > 0


def test_security_and_frozen_config():
    assert not os.path.exists(".env"), "Le fichier .env ne doit pas exister dans le depot."
    assert os.path.exists(".env.example")
    with open(os.path.join("configs", "frozen_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["seed"] == 42
    assert cfg["initial_capital_usd"] == 100000.0
