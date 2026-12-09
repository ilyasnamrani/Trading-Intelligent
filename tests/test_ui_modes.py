"""
Tests unitaires pour la Partie 3 (3 modes utilisateurs) et la vulgarisation (Partie 5).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ui_modes import (
    USER_MODES,
    RISK_PROFILES,
    BEGINNER_GLOSSARY,
    get_mode_key,
    describe_market_weather,
    explain_decision_plain,
    rate_sharpe_plain,
    simplify_paper_journal,
    build_beginner_comparison_table,
)
from backtest import run_simulation, compute_backtest_metrics
from paper import run_paper_trading_simulation


def test_user_modes_and_profiles():
    assert len(USER_MODES) == 3
    assert get_mode_key(USER_MODES[0]) == "debutant"
    assert get_mode_key(USER_MODES[1]) == "intermediaire"
    assert get_mode_key(USER_MODES[2]) == "expert"
    assert len(RISK_PROFILES) == 3
    assert len(BEGINNER_GLOSSARY) >= 5


def test_plain_language_translations():
    w_calm = describe_market_weather(0.010, 0.020, 0.045)
    w_storm = describe_market_weather(0.030, 0.055, 0.045)
    assert w_calm["niveau"] == "Calme"
    assert w_storm["niveau"] == "Eleve"

    t_var, _ = explain_decision_plain(0.0, 0.030, 0.055, 0.045, "CASH_VAR")
    t_long, _ = explain_decision_plain(1.0, 0.010, 0.020, 0.045, "LONG_GARCH")
    assert "abri" in t_var.lower()
    assert "investir" in t_long.lower()
    assert "excellent" in rate_sharpe_plain(1.8).lower()


def test_simplify_paper_journal_scaling():
    j_raw, _ = run_paper_trading_simulation(n_sessions=6, export_csv=False)
    j_simple = simplify_paper_journal(j_raw, scale_factor=0.1)
    assert len(j_simple) == 6
    assert "Conseil de l'IA" in j_simple.columns
    assert "Total portefeuille ($)" in j_simple.columns
    assert j_simple["Total portefeuille ($)"].iloc[-1] < 20_000


def test_beginner_comparison_table():
    import numpy as np
    import pandas as pd
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    df = pd.DataFrame({"r_actual": [0.01, -0.02, 0.015, -0.005, 0.01]}, index=dates)
    w = pd.DataFrame({"weight": [0.5, 0.5, 1.0, 0.5, 1.0], "reason": ["test"] * 5}, index=dates)
    sim, _ = run_simulation(df, w, initial_capital=10_000.0)
    m = compute_backtest_metrics(sim, "Test", initial_capital=10_000.0)
    tbl = build_beginner_comparison_table(m, m, m, user_capital=10_000.0)
    assert len(tbl) == 3
    assert "Perte moyenne jour de crise ($)" in tbl.columns
    assert "Équilibre Gain / Stress" in tbl.columns
