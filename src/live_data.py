"""
Module de donnees LIVE (Yahoo Finance) pour tous les niveaux utilisateurs.
Telecharge les nouvelles seances reelles apres le snapshot gele, execute l'audit
et le nettoyage D02, met a jour GARCH(1,1) Student-t (D04) et prolonge les
previsions des champions Classification & Regression jusqu'a la derniere seance.
"""

import json
import os
import sys
import urllib.request
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from arch import arch_model
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))

from data import clean_data, audit_quality, save_audit_record
from ml_models import compute_rsi, compute_macd, DATE_TRAIN_END, DATE_VAL_END, SEED
from dl_models import GRUClassifier, LSTMClassifier, build_temporal_splits, train_and_eval_torch_model, create_sequences

warnings.filterwarnings("ignore")

RAW_QQQ_PATH  = os.path.join("data", "raw", "QQQ_raw.csv")
RAW_SPY_PATH  = os.path.join("data", "raw", "SPY_raw.csv")
FEATURES_PATH = os.path.join("data", "processed", "features.csv")
GARCH_PATH    = os.path.join("data", "processed", "garch_volatility.csv")
ML_PREDS_PATH = os.path.join("data", "processed", "ml_predictions.csv")
ML_REG_PATH   = os.path.join("data", "processed", "ml_regression_predictions.csv")


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise un DataFrame Yahoo Finance (MultiIndex, timezone)."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out


def _fetch_yahoo_v8_chart(ticker: str, start_ts: pd.Timestamp) -> pd.DataFrame:
    """
    Telecharge directement les bougies journalieres via l'API JSON v8 de Yahoo Finance
    (beaucoup plus rapide et fiable que yfinance seul sur la derniere seance live).
    """
    p1 = int(pd.Timestamp(start_ts).timestamp()) - 2 * 86400
    p2 = int(pd.Timestamp.utcnow().timestamp()) + 2 * 86400
    last_err = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = (
            f"https://{host}/v8/finance/chart/{ticker}"
            f"?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            res = payload["chart"]["result"][0]
            ts = res.get("timestamp") or []
            if not ts:
                continue
            q = res["indicators"]["quote"][0]
            adj_list = res["indicators"].get("adjclose", [{}])
            adj = adj_list[0].get("adjclose") if adj_list else None

            close_s = pd.Series(q.get("close"), dtype="float64")
            if adj is not None and len(adj) == len(close_s):
                adj_s = pd.Series(adj, dtype="float64")
                close_final = adj_s.combine_first(close_s)
            else:
                close_final = close_s

            dates = (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert("America/New_York")
                .normalize()
                .tz_localize(None)
            )
            df = pd.DataFrame({
                "Open": pd.Series(q.get("open"), dtype="float64").values,
                "High": pd.Series(q.get("high"), dtype="float64").values,
                "Low": pd.Series(q.get("low"), dtype="float64").values,
                "Close": close_final.values,
                "Volume": pd.Series(q.get("volume"), dtype="float64").fillna(0).values,
            }, index=dates)
            df = df.dropna(subset=["Close"])
            for col in ("Open", "High", "Low"):
                df[col] = df[col].fillna(df["Close"])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if not df.empty:
                return df
        except Exception as exc:
            last_err = exc
    if last_err is not None:
        raise RuntimeError(f"Yahoo chart v8 ({ticker}): {last_err}")
    return pd.DataFrame()


def _fetch_single_ticker_resilient(ticker: str, start_ts: pd.Timestamp) -> pd.DataFrame:
    """Telecharge un ticker via Yahoo v8 puis repli sur yfinance avec date de fin explicite."""
    errors = []
    try:
        df = _fetch_yahoo_v8_chart(ticker, start_ts)
        if not df.empty:
            return df
    except Exception as exc:
        errors.append(str(exc))

    try:
        import yfinance as yf
        start_str = pd.Timestamp(start_ts).strftime("%Y-%m-%d")
        end_str = (pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        df_h = _normalize_yf_df(yf.Ticker(ticker).history(start=start_str, end=end_str, auto_adjust=True))
        if not df_h.empty:
            return df_h.dropna(subset=["Close"])
        df_d = _normalize_yf_df(yf.download(ticker, start=start_str, end=end_str, auto_adjust=True, progress=False))
        if not df_d.empty:
            return df_d.dropna(subset=["Close"])
    except Exception as exc:
        errors.append(f"yfinance ({ticker}): {exc}")

    if errors:
        raise RuntimeError(" | ".join(errors))
    return pd.DataFrame()


def fetch_yahoo_live_updates(last_hist_date: pd.Timestamp) -> tuple:
    """Telecharge les nouvelles seances QQQ et SPY depuis `last_hist_date`."""
    live_q = _fetch_single_ticker_resilient("QQQ", last_hist_date)
    try:
        live_s = _fetch_single_ticker_resilient("SPY", last_hist_date)
    except Exception:
        live_s = pd.DataFrame()
    return live_q, live_s


def build_live_bundle_from_frames(
    qqq_hist: pd.DataFrame,
    spy_hist: pd.DataFrame,
    feat_hist: pd.DataFrame,
    garch_hist: pd.DataFrame,
    ml_hist: pd.DataFrame,
    ml_reg_hist: pd.DataFrame,
    live_q: pd.DataFrame,
    live_s: pd.DataFrame,
    log_audit: bool = False,
) -> dict:
    """
    Fusionne l'historique gele avec les nouvelles seances Live, recalcule GARCH
    sans fuite et prolonge les predictions des champions Classification & Regression.
    """
    last_hist_date = qqq_hist.index.max()
    new_q = live_q[live_q.index > last_hist_date] if not live_q.empty else pd.DataFrame()
    new_s = live_s[live_s.index > last_hist_date] if not live_s.empty else pd.DataFrame()

    if new_q.empty:
        return {
            "live_ok": False,
            "reason": "Aucune nouvelle séance clôturée depuis le snapshot gelé.",
            "new_sessions_count": 0,
            "qqq_raw": qqq_hist,
            "spy_raw": spy_hist,
            "feat_df": feat_hist,
            "garch_df": garch_hist,
            "ml_df": ml_hist,
            "ml_reg_df": ml_reg_hist,
        }

    if log_audit:
        rep_q = audit_quality(new_q, "QQQ_LIVE")
        if not new_s.empty:
            rep_s = audit_quality(new_s, "SPY_LIVE")
            save_audit_record({"QQQ": rep_q, "SPY": rep_s}, source="streamlit_live_auto")
        else:
            save_audit_record({"QQQ": rep_q}, source="streamlit_live_auto")

    qqq_all = clean_data(pd.concat([qqq_hist, new_q]), "QQQ")
    spy_all = clean_data(pd.concat([spy_hist, new_s]) if not new_s.empty else spy_hist, "SPY")

    # Construction des 11 features jusqu'a la derniere seance live incluse
    df = pd.DataFrame(index=qqq_all.index)
    df["close_qqq"]  = qqq_all["Close"]
    df["close_spy"]  = spy_all["Close"].reindex(qqq_all.index, method="ffill")
    df["r_qqq"]      = np.log(df["close_qqq"] / df["close_qqq"].shift(1))
    df["r_spy"]      = np.log(df["close_spy"] / df["close_spy"].shift(1))
    df["r_qqq_lag1"] = df["r_qqq"].shift(1)
    df["r_qqq_lag2"] = df["r_qqq"].shift(2)
    df["r_qqq_lag5"] = df["r_qqq"].shift(5)
    df["r_spy_lag1"] = df["r_spy"].shift(1)
    df["vol_20"]     = df["r_qqq"].rolling(20).std()
    df["rsi_14"]     = compute_rsi(df["close_qqq"], 14)
    df["sma_ratio"]  = df["close_qqq"] / df["close_qqq"].rolling(20).mean() - 1.0
    _, _, macd_h     = compute_macd(df["close_qqq"])
    df["macd_diff"]  = macd_h
    df["target"]     = df["r_qqq"].shift(-1).fillna(0.0)

    # GARCH(1,1) Student-t ajuste STRICTEMENT sur Train (<= 2022-12-31) puis filtre via .fix()
    r_clean = df["r_qqq"].dropna()
    r_train = r_clean.loc[:DATE_TRAIN_END]
    am_tr = arch_model(r_train * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
    res_tr = am_tr.fit(disp="off", show_warning=False)
    nu = max(float(res_tr.params["nu"]), 2.1)
    mu = float(res_tr.params["mu"]) / 100.0

    am_full = arch_model(r_clean * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
    res_full = am_full.fix(res_tr.params)
    sigma_full = (res_full.conditional_volatility / 100.0).reindex(df.index).fillna(df["vol_20"]).bfill()

    q_05 = sp_stats.t.ppf(0.05, df=nu)
    q_01 = sp_stats.t.ppf(0.01, df=nu)
    pdf_05 = sp_stats.t.pdf(q_05, df=nu)
    es_factor_05 = -(pdf_05 / 0.05) * ((nu + q_05 ** 2) / (nu - 1.0))

    df["garch_vol"] = sigma_full
    garch_live_new = pd.DataFrame({
        "sigma_pred": sigma_full.values,
        "var_95": -(mu + q_05 * sigma_full.values),
        "var_99": -(mu + q_01 * sigma_full.values),
        "es_95": -(mu + es_factor_05 * sigma_full.values),
    }, index=df.index)
    garch_live_new = garch_live_new.loc[garch_live_new.index > garch_hist.index.max()]
    garch_merged = pd.concat([garch_hist, garch_live_new])
    garch_merged = garch_merged[~garch_merged.index.duplicated(keep="last")].sort_index()

    feature_cols = [
        "r_qqq", "r_qqq_lag1", "r_qqq_lag2", "r_qqq_lag5",
        "r_spy", "r_spy_lag1", "vol_20", "garch_vol",
        "rsi_14", "sma_ratio", "macd_diff",
    ]
    df_valid = df.dropna(subset=feature_cols).copy()
    df_valid["target_direction"] = (df_valid["target"] > 0).astype(int)

    # Ne predire que les seances au-dela du ml_hist existant
    last_ml_date = ml_hist.index.max()
    live_rows = df_valid.loc[df_valid.index > last_ml_date].copy()
    if live_rows.empty:
        return {
            "live_ok": False,
            "reason": "Aucune nouvelle séance exploitable après calcul des features.",
            "new_sessions_count": 0,
            "qqq_raw": qqq_hist,
            "spy_raw": spy_hist,
            "feat_df": feat_hist,
            "garch_df": garch_hist,
            "ml_df": ml_hist,
            "ml_reg_df": ml_reg_hist,
        }

    train_df = df_valid.loc[:DATE_TRAIN_END]
    val_df = df_valid.loc[(df_valid.index > DATE_TRAIN_END) & (df_valid.index <= DATE_VAL_END)]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols])
    X_v  = scaler.transform(val_df[feature_cols])
    X_lv = scaler.transform(live_rows[feature_cols])

    y_tr = train_df["target_direction"].values
    y_v  = val_df["target_direction"].values
    r_tr = train_df["target"].values
    r_v  = val_df["target"].values

    # ── Champions Classification sur les nouvelles seances Live ──
    lr_clf = LogisticRegression(penalty="l2", C=0.1, solver="lbfgs", random_state=SEED, max_iter=500).fit(X_tr, y_tr)
    rf_clf = RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_split=10,
        max_features="sqrt", random_state=SEED, n_jobs=-1
    ).fit(X_tr, y_tr)

    pre_live = scaler.transform(df_valid.loc[df_valid.index <= last_ml_date, feature_cols].iloc[-9:])
    X_cat = np.vstack([pre_live, X_lv])
    y_cat = np.concatenate([np.zeros(9), live_rows["target_direction"].values])
    r_cat = np.concatenate([np.zeros(9), live_rows["target"].values])

    seq_cls = build_temporal_splits({
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_v,    "y_val": y_v,
        "X_test": X_lv,  "y_test": live_rows["target_direction"].values,
    }, window=10, target_prefix="y")
    seq_cls["X_te"], _ = create_sequences(X_cat, y_cat, window=10)
    seq_cls["y_te"] = live_rows["target_direction"].values
    _, rt_gru, _ = train_and_eval_torch_model(
        GRUClassifier(len(feature_cols), hidden_dim=32, num_layers=2, dropout=0.3),
        seq_cls, "PyTorch_GRU", task="classification"
    )

    cls_new = pd.DataFrame(index=live_rows.index)
    cls_new["split"] = "test"
    cls_new["r_actual"] = live_rows["target"].values
    cls_new["target_direction"] = live_rows["target_direction"].values
    cls_probs = {
        "Logistic_L2_Ridge": lr_clf.predict_proba(X_lv)[:, 1],
        "Random_Forest": rf_clf.predict_proba(X_lv)[:, 1],
        "PyTorch_GRU": rt_gru["y_prob"],
    }
    for col in ml_hist.columns:
        if col in cls_new.columns:
            continue
        if col.startswith("prob_"):
            m = col[5:]
            cls_new[col] = cls_probs.get(m, cls_probs["Logistic_L2_Ridge"])
        elif col.startswith("pred_"):
            m = col[5:]
            p_arr = cls_probs.get(m, cls_probs["Logistic_L2_Ridge"])
            cls_new[col] = (p_arr >= 0.5).astype(int)

    ml_merged = pd.concat([ml_hist, cls_new[ml_hist.columns]])
    ml_merged = ml_merged[~ml_merged.index.duplicated(keep="last")].sort_index()

    # ── Champions Regression sur les nouvelles seances Live ──
    lasso_reg = Lasso(alpha=1e-3, random_state=SEED, max_iter=2000).fit(X_tr, r_tr)
    dt_reg = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=SEED).fit(X_tr, r_tr)

    seq_reg = build_temporal_splits({
        "X_train": X_tr, "r_train": r_tr,
        "X_val": X_v,    "r_val": r_v,
        "X_test": X_lv,  "r_test": live_rows["target"].values,
    }, window=10, target_prefix="r")
    seq_reg["X_te"], _ = create_sequences(X_cat, r_cat, window=10)
    seq_reg["y_te"] = live_rows["target"].values
    _, rt_lstm, _ = train_and_eval_torch_model(
        LSTMClassifier(len(feature_cols), hidden_dim=32, num_layers=2, dropout=0.3),
        seq_reg, "PyTorch_LSTM_Reg", lr=5e-4, task="regression"
    )

    if ml_reg_hist is not None and not ml_reg_hist.empty:
        reg_new = pd.DataFrame(index=live_rows.index)
        reg_new["split"] = "test"
        reg_new["r_actual"] = live_rows["target"].values
        reg_new["target_direction"] = live_rows["target_direction"].values
        reg_preds = {
            "Lasso_Regressor": lasso_reg.predict(X_lv),
            "Decision_Tree_Reg": dt_reg.predict(X_lv),
            "PyTorch_LSTM_Reg": rt_lstm["r_pred"],
        }
        for col in ml_reg_hist.columns:
            if col in reg_new.columns:
                continue
            if col.startswith("pred_ret_"):
                m = col[len("pred_ret_"):]
                reg_new[col] = reg_preds.get(m, reg_preds["Lasso_Regressor"])
        ml_reg_merged = pd.concat([ml_reg_hist, reg_new[ml_reg_hist.columns]])
        ml_reg_merged = ml_reg_merged[~ml_reg_merged.index.duplicated(keep="last")].sort_index()
    else:
        ml_reg_merged = pd.DataFrame()

    # Mettre a jour feat_df avec les colonnes attendues par l'app
    feat_cols_base = [c for c in feat_hist.columns if c in df_valid.columns]
    feat_new = df_valid.loc[df_valid.index > feat_hist.index.max(), feat_cols_base]
    feat_merged = pd.concat([feat_hist, feat_new])
    feat_merged = feat_merged[~feat_merged.index.duplicated(keep="last")].sort_index()

    return {
        "live_ok": True,
        "new_sessions_count": int(len(new_q)),
        "last_date": qqq_all.index.max().strftime("%Y-%m-%d"),
        "qqq_raw": qqq_all,
        "spy_raw": spy_all,
        "feat_df": feat_merged,
        "garch_df": garch_merged,
        "ml_df": ml_merged,
        "ml_reg_df": ml_reg_merged,
    }


def load_live_market_bundle(
    qqq_hist: pd.DataFrame,
    spy_hist: pd.DataFrame,
    feat_hist: pd.DataFrame,
    garch_hist: pd.DataFrame,
    ml_hist: pd.DataFrame,
    ml_reg_hist: pd.DataFrame,
    log_audit: bool = False,
) -> dict:
    """Telecharge Yahoo Finance et retourne le bundle Live (ou snapshot si echec reseau)."""
    try:
        live_q, live_s = fetch_yahoo_live_updates(qqq_hist.index.max())
        return build_live_bundle_from_frames(
            qqq_hist, spy_hist, feat_hist, garch_hist, ml_hist, ml_reg_hist,
            live_q, live_s, log_audit=log_audit
        )
    except Exception as exc:
        return {
            "live_ok": False,
            "reason": str(exc),
            "new_sessions_count": 0,
            "qqq_raw": qqq_hist,
            "spy_raw": spy_hist,
            "feat_df": feat_hist,
            "garch_df": garch_hist,
            "ml_df": ml_hist,
            "ml_reg_df": ml_reg_hist,
        }
