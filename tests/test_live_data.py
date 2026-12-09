"""
Tests unitaires et d'integration pour le flux de donnees LIVE (src/live_data.py).
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from live_data import (
    RAW_QQQ_PATH,
    RAW_SPY_PATH,
    FEATURES_PATH,
    GARCH_PATH,
    ML_PREDS_PATH,
    ML_REG_PATH,
    build_live_bundle_from_frames,
)
from paper import run_paper_trading_from_frames


def test_live_bundle_extension_and_fallback():
    qqq_hist = pd.read_csv(RAW_QQQ_PATH, index_col=0, parse_dates=True)
    spy_hist = pd.read_csv(RAW_SPY_PATH, index_col=0, parse_dates=True)
    feat_hist = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    garch_hist = pd.read_csv(GARCH_PATH, index_col=0, parse_dates=True)
    ml_hist = pd.read_csv(ML_PREDS_PATH, index_col=0, parse_dates=True)
    ml_reg_hist = pd.read_csv(ML_REG_PATH, index_col=0, parse_dates=True)

    # 1. Repli hors-ligne si aucune nouvelle donnee
    fb = build_live_bundle_from_frames(
        qqq_hist, spy_hist, feat_hist, garch_hist, ml_hist, ml_reg_hist,
        pd.DataFrame(), pd.DataFrame(), log_audit=False
    )
    assert not fb["live_ok"]
    assert len(fb["ml_df"]) == len(ml_hist)

    # 2. Extension avec 12 nouvelles seances simulees apres la derniere date
    last_dt = qqq_hist.index.max()
    new_dates = pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=12)
    rng = np.random.default_rng(123)
    q_px = float(qqq_hist["Close"].iloc[-1]) * np.exp(np.cumsum(rng.normal(0.001, 0.012, len(new_dates))))
    s_px = float(spy_hist["Close"].iloc[-1]) * np.exp(np.cumsum(rng.normal(0.0008, 0.009, len(new_dates))))

    live_q = pd.DataFrame({"Open": q_px, "High": q_px * 1.005, "Low": q_px * 0.995, "Close": q_px, "Volume": 1_000_000}, index=new_dates)
    live_s = pd.DataFrame({"Open": s_px, "High": s_px * 1.004, "Low": s_px * 0.996, "Close": s_px, "Volume": 1_500_000}, index=new_dates)

    live = build_live_bundle_from_frames(
        qqq_hist, spy_hist, feat_hist, garch_hist, ml_hist, ml_reg_hist,
        live_q, live_s, log_audit=False
    )
    assert live["live_ok"]
    assert live["new_sessions_count"] == 12
    assert live["ml_df"].index.max() == new_dates[-1]
    assert live["ml_reg_df"].index.max() == new_dates[-1]
    assert live["garch_df"].index.max() == new_dates[-1]
    assert live["ml_df"].isnull().sum().sum() == 0
    assert live["ml_reg_df"].isnull().sum().sum() == 0

    j_cls, s_cls = run_paper_trading_from_frames(
        live["feat_df"], live["garch_df"], live["ml_df"], "PyTorch_GRU", is_regression=False, n_sessions=10
    )
    j_reg, s_reg = run_paper_trading_from_frames(
        live["feat_df"], live["garch_df"], live["ml_reg_df"], "PyTorch_LSTM_Reg", is_regression=True, n_sessions=10
    )
    assert j_cls["Date"].iloc[-1] == new_dates[-1].strftime("%Y-%m-%d")
    assert j_reg["Date"].iloc[-1] == new_dates[-1].strftime("%Y-%m-%d")
    assert s_cls["capital_final"] > 0 and s_reg["capital_final"] > 0
