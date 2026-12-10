"""
Tests unitaires pour la plateforme de trading virtuel et graphiques (src/trading_desk.py).
"""

import os
import sys
import tempfile
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from trading_desk import (
    DEFAULT_FEE_RATE,
    create_portfolio,
    load_portfolio,
    save_portfolio,
    max_buyable_amount,
    compute_portfolio_valuation,
    execute_order,
    compute_ai_rebalance_order,
    prepare_chart_dataframe,
    build_trading_platform_chart,
    build_portfolio_equity_chart,
)


def test_buy_sell_validation_and_pnl():
    pf = create_portfolio(initial_capital=10_000.0, asset_name="QQQ")

    # Achat valide de 4 000 $ a 500 $/part => 8 parts, frais 4 $
    pf, tr_buy = execute_order(pf, side="BUY", asset_name="QQQ", price=500.0, trade_date="2026-12-01", amount_usd=4_000.0)
    assert tr_buy["Ordre"] == "ACHAT"
    assert abs(tr_buy["Quantite"] - 8.0) < 1e-6
    assert abs(pf["cash"] - (10_000.0 - 4_000.0 - 4.0)) < 1e-4

    # Achat depassant le cash doit etre rejete
    try:
        execute_order(pf, side="BUY", asset_name="QQQ", price=500.0, trade_date="2026-12-02", amount_usd=9_000.0)
        raise AssertionError("Aurait du lever ValueError pour fonds insuffisants")
    except ValueError:
        pass

    # Vente partielle (4 parts a 550 $) => gain realise positif
    pf, tr_sell = execute_order(pf, side="SELL", asset_name="QQQ", price=550.0, trade_date="2026-12-03", shares=4.0)
    assert tr_sell["Ordre"] == "VENTE"
    assert tr_sell["PnL_Realise_$"] > 0
    assert abs(pf["positions"]["QQQ"]["shares"] - 4.0) < 1e-6

    # Vente depassant les parts detenues doit etre rejetee
    try:
        execute_order(pf, side="SELL", asset_name="QQQ", price=550.0, trade_date="2026-12-04", shares=10.0)
        raise AssertionError("Aurait du lever ValueError pour position insuffisante")
    except ValueError:
        pass

    # Achat max du cash restant ne doit jamais echouer
    max_amt = max_buyable_amount(pf["cash"], DEFAULT_FEE_RATE)
    pf, _ = execute_order(pf, side="BUY", asset_name="QQQ", price=550.0, trade_date="2026-12-05", amount_usd=max_amt)
    assert pf["cash"] >= 0.0


def test_ai_rebalance_and_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        p_file = os.path.join(tmpdir, "pf.json")
        pf = create_portfolio(initial_capital=20_000.0, asset_name="QQQ")
        reb_buy = compute_ai_rebalance_order(pf, "QQQ", target_weight=0.80, current_price=500.0)
        assert reb_buy["action"] == "BUY"
        pf, _ = execute_order(pf, side="BUY", asset_name="QQQ", price=500.0, trade_date="2026-12-08", amount_usd=reb_buy["amount_usd"])
        save_portfolio(pf, p_file)
        loaded = load_portfolio(p_file, asset_name="QQQ")
        assert len(loaded["trades"]) == 1

        reb_sell = compute_ai_rebalance_order(loaded, "QQQ", target_weight=0.0, current_price=510.0)
        assert reb_sell["action"] == "SELL"
        val = compute_portfolio_valuation(loaded, "QQQ", current_price=510.0, current_date="2026-12-09")
        assert val["total_equity"] > 20_000.0


def test_trading_charts_ohlcv_and_close_only():
    qqq = pd.read_csv(os.path.join("data", "raw", "QQQ_raw.csv"), index_col=0, parse_dates=True)
    pf = create_portfolio(10_000.0, "QQQ")
    d1 = qqq.index[-10].strftime("%Y-%m-%d")
    p1 = float(qqq["Close"].iloc[-10])
    d2 = qqq.index[-3].strftime("%Y-%m-%d")
    p2 = float(qqq["Close"].iloc[-3])
    pf, _ = execute_order(pf, "BUY", "QQQ", p1, d1, amount_usd=3_000.0)
    pf, _ = execute_order(pf, "SELL", "QQQ", p2, d2, shares=2.0)

    c_df = prepare_chart_dataframe(qqq, n_bars=60)
    spec_ohlc = build_trading_platform_chart(c_df, trades=pf["trades"], asset_name="QQQ").to_dict()
    assert "vconcat" in spec_ohlc

    # Cas Close-only (donnees custom sans Open/High/Low/Volume)
    close_only = qqq[["Close"]].copy()
    c_only_df = prepare_chart_dataframe(close_only, n_bars=60)
    spec_line = build_trading_platform_chart(c_only_df, trades=pf["trades"], asset_name="QQQ").to_dict()
    assert "vconcat" in spec_line

    eq_spec = build_portfolio_equity_chart(pf, 10_200.0, qqq.index[-1].strftime("%Y-%m-%d")).to_dict()
    assert "layer" in eq_spec
