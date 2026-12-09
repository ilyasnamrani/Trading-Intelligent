"""
Tests unitaires et d'integration pour la Partie 2 (Donnees personnalisees).
"""

import io
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from custom_data import (
    load_uploaded_dataframe,
    detect_ohlcv_columns,
    run_custom_pipeline,
)
from paper import run_custom_paper_trading
from backtest import run_simulation
from strategy import generate_strategy_weights, generate_regression_strategy_weights


def _make_synthetic_csv(n_days=240, sep=",", with_ohlcv=False, with_extra=False, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rets = rng.normal(0.0005, 0.015, size=n_days)
    close = 100.0 * np.exp(np.cumsum(rets))

    data = {"Date": dates.strftime("%Y-%m-%d"), "Close": np.round(close, 4)}
    if with_ohlcv:
        data["Open"] = np.round(close * (1 + rng.normal(0, 0.002, n_days)), 4)
        data["High"] = np.maximum(data["Open"], data["Close"]) * 1.005
        data["Low"] = np.minimum(data["Open"], data["Close"]) * 0.995
        data["Volume"] = rng.integers(500_000, 2_000_000, size=n_days)
    if with_extra:
        data["Sentiment_Score"] = rng.normal(0.0, 1.0, size=n_days)

    df = pd.DataFrame(data)
    buf = io.BytesIO()
    df.to_csv(buf, sep=sep, index=False)
    buf.seek(0)
    return buf


def test_custom_minimal_csv_semicolon_and_dl():
    buf = _make_synthetic_csv(n_days=220, sep=";", with_ohlcv=False, seed=11)
    raw_df = load_uploaded_dataframe(buf, "mon_actif.csv")
    det = detect_ohlcv_columns(raw_df)
    assert det["date"] == "Date"
    assert det["close"] == "Close"

    bundle = run_custom_pipeline(
        raw_df,
        mapping={"date": det["date"], "close": det["close"]},
        include_dl=True,
        asset_name="MON_ACTIF",
        log_audit=False,
    )
    assert not bundle["has_benchmark"]
    assert len(bundle["cls_champions"]) == 3
    assert len(bundle["reg_champions"]) == 3
    assert (bundle["garch_df"]["sigma_pred"] > 0).all()
    assert (bundle["garch_df"]["var_99"] > bundle["garch_df"]["var_95"]).all()
    assert bundle["ml_df"].isnull().sum().sum() == 0
    assert bundle["ml_reg_df"].isnull().sum().sum() == 0

    # Verification strategy + backtest + paper trading sur le bundle custom
    test_cls = bundle["ml_df"].join(bundle["garch_df"][["sigma_pred", "var_95", "es_95"]], how="inner")
    test_cls = test_cls[test_cls["split"] == "test"]
    w_cls = generate_strategy_weights(test_cls, f"prob_{bundle['cls_champions'][0]}")
    sim_cls, _ = run_simulation(test_cls, w_cls, strategy_name="Custom_CLS")
    assert len(sim_cls) == len(test_cls)

    test_reg = bundle["ml_reg_df"].join(bundle["garch_df"][["sigma_pred", "var_95", "es_95"]], how="inner")
    test_reg = test_reg[test_reg["split"] == "test"]
    w_reg = generate_regression_strategy_weights(test_reg, f"pred_ret_{bundle['reg_champions'][0]}")
    sim_reg, _ = run_simulation(test_reg, w_reg, strategy_name="Custom_REG")
    assert len(sim_reg) == len(test_reg)

    journal_pt, summary_pt = run_custom_paper_trading(
        bundle, model_name=bundle["reg_champions"][0], is_regression=True, n_sessions=8
    )
    assert len(journal_pt) == 8
    assert summary_pt["capital_final"] > 0


def test_custom_with_benchmark_and_extra_feature():
    asset_buf = _make_synthetic_csv(n_days=240, sep=",", with_ohlcv=True, with_extra=True, seed=21)
    bench_buf = _make_synthetic_csv(n_days=240, sep=",", with_ohlcv=False, seed=99)

    raw_asset = load_uploaded_dataframe(asset_buf, "asset.csv")
    raw_bench = load_uploaded_dataframe(bench_buf, "bench.csv")
    det_a = detect_ohlcv_columns(raw_asset)
    det_b = detect_ohlcv_columns(raw_bench)

    bundle = run_custom_pipeline(
        raw_asset,
        mapping=det_a,
        raw_bench_df=raw_bench,
        bench_mapping={"date": det_b["date"], "close": det_b["close"]},
        extra_cols=["Sentiment_Score"],
        include_dl=False,
        asset_name="ASSET",
        bench_name="BENCH",
        log_audit=False,
    )
    assert bundle["has_benchmark"]
    assert "ext_Sentiment_Score" in bundle["feature_cols"]
    assert "r_spy" in bundle["feature_cols"]
    assert "garch_vol" in bundle["feature_cols"]


def test_custom_too_few_rows_raises():
    short_buf = _make_synthetic_csv(n_days=60, sep=",", seed=5)
    raw_short = load_uploaded_dataframe(short_buf, "short.csv")
    det = detect_ohlcv_columns(raw_short)
    try:
        run_custom_pipeline(raw_short, mapping={"date": det["date"], "close": det["close"]}, log_audit=False)
        assert False, "Devrait lever ValueError si < 120 seances"
    except ValueError:
        pass
