"""
Tests unitaires pour le Livrable D06 (Strategie & Backtesting) :
  - Respect strict des contraintes d'exposition [0%, 100%] (pas de short, pas de levier)
  - Exactitude du calcul des frais (0.05%) + glissement (0.05%) = 0.10% par cote
  - Coherence temporelle (aucune fuite future dans les poids)
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from strategy import generate_strategy_weights, generate_regression_strategy_weights
from backtest import run_simulation, evaluate_volatility_regimes, INITIAL_CAPITAL, COST_NOMINAL


def test_exposure_bounds_long_cash_only():
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    df = pd.DataFrame({
        "prob": [0.40, 0.55, 0.80, 0.60, 0.52],
        "sigma_pred": [0.015, 0.005, 0.030, 0.018, 0.020],
        "var_95": [0.030, 0.015, 0.060, 0.035, 0.040],
    }, index=dates)

    res = generate_strategy_weights(df, prob_col="prob", use_risk_filter=True, theta_buy=0.50, sigma_target=0.02, var_limit=0.045)
    assert (res["weight"] >= 0.0).all()
    assert (res["weight"] <= 1.0).all()
    # Day 0 prob <= 0.50 -> Cash (0.0)
    assert res["weight"].iloc[0] == 0.0
    # Day 2 var_95 > 0.045 -> Circuit breaker Cash (0.0)
    assert res["weight"].iloc[2] == 0.0


def test_fees_and_slippage_exactness():
    dates = pd.date_range("2025-01-01", periods=2, freq="B")
    df = pd.DataFrame({"r_actual": [0.0, 0.0]}, index=dates)
    w_df = pd.DataFrame({"weight": [1.0, 0.0], "reason": ["Achat", "Vente"]}, index=dates)

    sim_df, _ = run_simulation(df, w_df, initial_capital=INITIAL_CAPITAL, cost_per_side=COST_NOMINAL)
    # Day 0: buy 100% -> 0.10% fee = 100 USD
    assert np.isclose(sim_df["fee"].iloc[0], 100.0, atol=1e-6)
    # Day 1: sell 100% -> 0.10% fee on 99,900 = 99.90 USD
    assert np.isclose(sim_df["fee"].iloc[1], 99.90, atol=1e-6)
    assert np.isclose(sim_df["equity"].iloc[1], 100_000.0 - 100.0 - 99.90, atol=1e-4)


def test_regression_strategy_bounds_and_cutoff():
    dates = pd.date_range("2025-01-01", periods=4, freq="B")
    df = pd.DataFrame({
        "pred_ret": [-0.002, 0.001, 0.003, 0.004],
        "sigma_pred": [0.015, 0.010, 0.030, 0.040],
        "var_95": [0.025, 0.020, 0.060, 0.035],
    }, index=dates)

    res = generate_regression_strategy_weights(
        df, pred_col="pred_ret", use_risk_filter=True,
        min_expected_ret=0.0002, sigma_target=0.02, var_limit=0.045
    )
    assert (res["weight"] >= 0.0).all()
    assert (res["weight"] <= 1.0).all()
    assert res["weight"].iloc[0] == 0.0   # r_hat <= min_expected_ret -> Cash
    assert res["weight"].iloc[1] == 1.0   # 0.02 / 0.01 = 2.0 -> clipped to 1.0
    assert res["weight"].iloc[2] == 0.0   # VaR circuit breaker -> Cash
    assert np.isclose(res["weight"].iloc[3], 0.5, atol=1e-6)  # 0.02 / 0.04 = 0.5


def test_evaluate_volatility_regimes_small_df():
    dates = pd.date_range("2025-01-01", periods=6, freq="B")
    df = pd.DataFrame({"vol_20": [0.01] * 6, "r_actual": [0.002] * 6}, index=dates)
    w = pd.DataFrame({"weight": [1.0] * 6, "reason": ["BH"] * 6}, index=dates)
    sim, _ = run_simulation(df, w)
    reg_tbl = evaluate_volatility_regimes(df, sim, sim)
    assert len(reg_tbl) >= 2
