"""
Tests unitaires et d'integration pour la Partie 4 (Re-entrainement periodique Walk-Forward).
"""

import os
import sys
import tempfile
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "models"))

from ml_models import build_ml_dataset
from retraining import (
    DEFAULT_RETRAIN_PERIOD,
    RETRAIN_STRATEGY_OPTIONS,
    check_retraining_needed,
    record_retraining_event,
    run_walk_forward_retraining,
)


def test_walk_forward_head_only_and_hybrid_pytorch():
    assert set(RETRAIN_STRATEGY_OPTIONS.values()) == {"hybrid", "head_only", "full"}
    feat_df, feature_cols = build_ml_dataset()
    ml_df = pd.read_csv(os.path.join("data", "processed", "ml_predictions.csv"), index_col=0, parse_dates=True)
    eval_dates = ml_df[ml_df["split"] == "test"].index[:84]

    res_head = run_walk_forward_retraining(
        feat_df=feat_df,
        feature_cols=feature_cols,
        eval_dates=eval_dates,
        model_name="PyTorch_GRU",
        is_regression=False,
        period_days=21,
        retrain_strategy="head_only",
    )
    assert res_head["n_cycles"] == 4
    assert all("tête seule" in t for t in res_head["cycles_df"]["Type_Maj"])

    res_hyb = run_walk_forward_retraining(
        feat_df=feat_df,
        feature_cols=feature_cols,
        eval_dates=eval_dates,
        model_name="PyTorch_LSTM_Reg",
        is_regression=True,
        period_days=21,
        retrain_strategy="hybrid",
    )
    assert res_hyb["n_cycles"] == 4
    types = list(res_hyb["cycles_df"]["Type_Maj"])
    assert any("tête seule" in t for t in types)
    assert any("Complet" in t for t in types)


def test_walk_forward_classification_and_regression():
    feat_df, feature_cols = build_ml_dataset()
    ml_df = pd.read_csv(os.path.join("data", "processed", "ml_predictions.csv"), index_col=0, parse_dates=True)
    eval_dates = ml_df[ml_df["split"] == "test"].index[:84]

    res_cls = run_walk_forward_retraining(
        feat_df=feat_df,
        feature_cols=feature_cols,
        eval_dates=eval_dates,
        model_name="Logistic_L2_Ridge",
        is_regression=False,
        period_days=DEFAULT_RETRAIN_PERIOD,
        window_mode="expanding",
    )
    assert res_cls["n_cycles"] == 4
    assert len(res_cls["metrics_table"]) == 2
    assert len(res_cls["equity_df"]) == len(eval_dates)
    assert res_cls["cycles_df"]["Seances_Train"].is_monotonic_increasing

    res_reg = run_walk_forward_retraining(
        feat_df=feat_df,
        feature_cols=feature_cols,
        eval_dates=eval_dates,
        model_name="Lasso_Regressor",
        is_regression=True,
        period_days=DEFAULT_RETRAIN_PERIOD,
        window_mode="sliding",
        sliding_window_size=500,
    )
    assert res_reg["n_cycles"] == 4
    assert "RMSE_%" in res_reg["metrics_table"].columns
    assert (res_reg["metrics_table"]["Capital_Final_$"] > 0).all()


def test_registry_trigger_logic():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg_file = os.path.join(tmpdir, "model_registry.json")
        record_retraining_event(
            latest_data_date="2026-01-01",
            current_n_sessions=1000,
            period_days=21,
            models_retrained=["PyTorch_GRU"],
            registry_path=reg_file,
        )
        st_ok = check_retraining_needed("2026-01-15", 1010, period_days=21, registry_path=reg_file)
        assert not st_ok["needs_retrain"]
        assert st_ok["new_sessions"] == 10

        st_due = check_retraining_needed("2026-02-05", 1021, period_days=21, registry_path=reg_file)
        assert st_due["needs_retrain"]
        assert st_due["new_sessions"] == 21
