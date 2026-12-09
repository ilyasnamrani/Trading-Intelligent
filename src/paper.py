"""
D07 / D08 - Moteur de Paper Trading (Simulation sur nouvelles seances reelles)
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Conformite au cahier des charges :
  - Mode DEMO sans reseau utilisant les fichiers geles locaux.
  - Mode Live : telechargement des nouvelles seances reelles apres le 2026-10-30
    via yfinance + audit/nettoyage automatique + inference avec les modeles geles.
  - Chaque seance produit : date, signal, ordre fictif eventuel, exposition cible,
    etat du portefeuille (Cash + Position) et raison explicite de la decision.
  - Journal exportable au format CSV (data/processed/paper_trading_journal.csv).
"""

import os
import sys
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
from strategy import generate_strategy_weights, generate_regression_strategy_weights
from ml_models import compute_rsi, compute_macd, DATE_TRAIN_END, SEED
from dl_models import GRUClassifier, LSTMClassifier, build_temporal_splits, train_and_eval_torch_model

RAW_QQQ_PATH   = os.path.join("data", "raw", "QQQ_raw.csv")
RAW_SPY_PATH   = os.path.join("data", "raw", "SPY_raw.csv")
FEATURES_PATH  = os.path.join("data", "processed", "features.csv")
GARCH_PATH     = os.path.join("data", "processed", "garch_volatility.csv")
ML_PREDS_PATH  = os.path.join("data", "processed", "ml_predictions.csv")
ML_REG_PATH    = os.path.join("data", "processed", "ml_regression_predictions.csv")
PAPER_LOG_PATH = os.path.join("data", "processed", "paper_trading_journal.csv")

REGRESSION_CHAMPIONS = ("PyTorch_LSTM_Reg", "Lasso_Regressor", "Decision_Tree_Reg")

INITIAL_PAPER_CAPITAL = 100_000.0
COST_PER_SIDE         = 0.0010  # 0.05% frais + 0.05% glissement


def _simulate_from_dataframe(
    paper_df: pd.DataFrame,
    signal_col: str,
    use_risk_filter: bool,
    theta_buy: float,
    sigma_target: float,
    var_limit: float,
    initial_capital: float,
    export_csv: bool,
    is_regression: bool = False,
    min_expected_ret: float = 0.0002,
) -> tuple:
    """Simule les ordres fictifs jour par jour sur paper_df (Classification ou Regression)."""
    if is_regression:
        sig_df = generate_regression_strategy_weights(
            paper_df,
            pred_col=signal_col,
            use_risk_filter=use_risk_filter,
            min_expected_ret=min_expected_ret,
            sigma_target=sigma_target,
            var_limit=var_limit,
        )
    else:
        sig_df = generate_strategy_weights(
            paper_df,
            prob_col=signal_col,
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
        sig_val = float(paper_df[signal_col].iloc[i])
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

        row = {
            "Date": dt.strftime("%Y-%m-%d"),
            "Prix_QQQ_$": round(close_px, 2),
        }
        if is_regression:
            row["Rendement_Prevu_%"] = round(sig_val * 100, 4)
        else:
            row["Prob_Hausse"] = round(sig_val, 4)
        row.update({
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
        rows.append(row)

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


def run_paper_trading_from_frames(
    feat_df: pd.DataFrame,
    garch_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    model_name: str,
    is_regression: bool = False,
    n_sessions: int = 10,
    use_risk_filter: bool = True,
    theta_buy: float = 0.49,
    min_expected_ret: float = 0.0002,
    sigma_target: float = 0.0200,
    var_limit: float = 0.0450,
    initial_capital: float = INITIAL_PAPER_CAPITAL,
    export_csv: bool = False,
) -> tuple:
    """Simule les n_sessions dernieres seances Test a partir de DataFrames en memoire (Live, Demo ou Custom)."""
    merged = preds_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
    merged = merged.join(feat_df[["close_qqq", "vol_20"]], how="inner")
    test_df = merged[merged["split"] == "test"].copy()

    n_sessions = max(5, min(int(n_sessions), len(test_df)))
    paper_df = test_df.iloc[-n_sessions:].copy()
    signal_col = f"pred_ret_{model_name}" if is_regression else f"prob_{model_name}"
    if signal_col not in paper_df.columns:
        raise ValueError(f"Modele '{model_name}' introuvable dans les previsions.")

    return _simulate_from_dataframe(
        paper_df, signal_col, use_risk_filter, theta_buy, sigma_target, var_limit,
        initial_capital, export_csv, is_regression=is_regression, min_expected_ret=min_expected_ret
    )


def run_paper_trading_simulation(
    model_name: str = "PyTorch_GRU",
    n_sessions: int = 10,
    use_risk_filter: bool = True,
    theta_buy: float = 0.49,
    sigma_target: float = 0.0200,
    var_limit: float = 0.0450,
    initial_capital: float = INITIAL_PAPER_CAPITAL,
    export_csv: bool = True,
    min_expected_ret: float = 0.0002,
) -> tuple:
    """Mode DEMO hors-ligne sur les `n_sessions` dernieres seances du snapshot gele."""
    feat_df  = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    garch_df = pd.read_csv(GARCH_PATH, index_col=0, parse_dates=True)
    is_reg = model_name in REGRESSION_CHAMPIONS
    preds_df = pd.read_csv(ML_REG_PATH if is_reg else ML_PREDS_PATH, index_col=0, parse_dates=True)

    return run_paper_trading_from_frames(
        feat_df=feat_df, garch_df=garch_df, preds_df=preds_df,
        model_name=model_name, is_regression=is_reg, n_sessions=n_sessions,
        use_risk_filter=use_risk_filter, theta_buy=theta_buy,
        min_expected_ret=min_expected_ret, sigma_target=sigma_target,
        var_limit=var_limit, initial_capital=initial_capital, export_csv=export_csv,
    )


def run_custom_paper_trading(
    custom_bundle: dict,
    model_name: str,
    is_regression: bool = False,
    n_sessions: int = 10,
    use_risk_filter: bool = True,
    theta_buy: float = 0.49,
    min_expected_ret: float = 0.0002,
    sigma_target: float = 0.0200,
    var_limit: float = 0.0450,
    initial_capital: float = INITIAL_PAPER_CAPITAL,
) -> tuple:
    """Simulation Paper Trading sur les dernieres seances Test d'un jeu de donnees personnalise."""
    preds_df = custom_bundle["ml_reg_df"] if is_regression else custom_bundle["ml_df"]
    return run_paper_trading_from_frames(
        feat_df=custom_bundle["feat_df"], garch_df=custom_bundle["garch_df"], preds_df=preds_df,
        model_name=model_name, is_regression=is_regression, n_sessions=n_sessions,
        use_risk_filter=use_risk_filter, theta_buy=theta_buy,
        min_expected_ret=min_expected_ret, sigma_target=sigma_target,
        var_limit=var_limit, initial_capital=initial_capital, export_csv=False,
    )


def run_live_paper_trading(
    model_name: str = "PyTorch_GRU",
    n_sessions: int = 10,
    use_risk_filter: bool = True,
    theta_buy: float = 0.49,
    sigma_target: float = 0.0200,
    var_limit: float = 0.0450,
    initial_capital: float = INITIAL_PAPER_CAPITAL,
    export_csv: bool = True,
    min_expected_ret: float = 0.0002,
) -> tuple:
    """
    Mode Live : telecharge les nouvelles seances reelles apres le 2026-10-30,
    execute l'audit + nettoyage automatique (D02), calcule les features,
    applique GARCH(1,1) Student-t (D04) et les modeles geles (D05) pour
    simuler les ordres sur les nouvelles seances reelles.
    """
    import yfinance as yf

    qqq_hist = pd.read_csv(RAW_QQQ_PATH, index_col=0, parse_dates=True)
    spy_hist = pd.read_csv(RAW_SPY_PATH, index_col=0, parse_dates=True)
    last_hist_date = qqq_hist.index.max()

    qqq_new = yf.download("QQQ", start="2026-10-31", auto_adjust=True, progress=False)
    spy_new = yf.download("SPY", start="2026-10-31", auto_adjust=True, progress=False)
    if isinstance(qqq_new.columns, pd.MultiIndex):
        qqq_new.columns = qqq_new.columns.get_level_values(0)
    if isinstance(spy_new.columns, pd.MultiIndex):
        spy_new.columns = spy_new.columns.get_level_values(0)

    if qqq_new.empty or spy_new.empty:
        raise ValueError("Aucune nouvelle donnee disponible via Yahoo Finance.")

    # Audit & Nettoyage automatique des nouvelles donnees (D02)
    rep_q = audit_quality(qqq_new, "QQQ_LIVE")
    rep_s = audit_quality(spy_new, "SPY_LIVE")
    save_audit_record({"QQQ": rep_q, "SPY": rep_s}, source="paper_trading_live")

    qqq_all = clean_data(pd.concat([qqq_hist, qqq_new]), "QQQ")
    spy_all = clean_data(pd.concat([spy_hist, spy_new]), "SPY")

    # Construction des 11 features sans fuite temporelle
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
    df["r_actual"]   = df["r_qqq"].shift(-1).fillna(0.0)  # 0.0 pour la derniere seance non cloturee

    # GARCH(1,1) Student-t sur toute la serie filtree
    r_series = df["r_qqq"].dropna() * 100.0
    am = arch_model(r_series, mean="Constant", vol="Garch", p=1, q=1, dist="t")
    res_g = am.fit(disp="off", show_warning=False)
    nu = float(res_g.params["nu"])
    mu = float(res_g.params["mu"]) / 100.0
    q_05 = sp_stats.t.ppf(0.05, df=nu)
    df["sigma_pred"] = (res_g.conditional_volatility / 100.0).reindex(df.index).fillna(df["vol_20"])
    df["garch_vol"]  = df["sigma_pred"]
    df["var_95"]     = -(mu + q_05 * df["sigma_pred"])

    feature_cols = [
        "r_qqq", "r_qqq_lag1", "r_qqq_lag2", "r_qqq_lag5",
        "r_spy", "r_spy_lag1", "vol_20", "garch_vol",
        "rsi_14", "sma_ratio", "macd_diff",
    ]
    df = df.dropna(subset=feature_cols).copy()
    df["target_direction"] = (df["r_actual"] > 0).astype(int)

    # Entrainement gele STRICTEMENT sur Train (<= 2022-12-31)
    train_df = df.loc[:DATE_TRAIN_END]
    live_df  = df.loc[df.index > last_hist_date].copy()
    if live_df.empty:
        raise ValueError("Pas de nouvelles seances apres le 2026-10-30.")

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols])
    y_tr = train_df["target_direction"].values
    r_tr = train_df["r_actual"].values
    X_lv = scaler.transform(live_df[feature_cols])

    is_reg = model_name in REGRESSION_CHAMPIONS
    if model_name == "Logistic_L2_Ridge":
        clf = LogisticRegression(penalty="l2", C=0.1, solver="lbfgs", random_state=SEED, max_iter=500)
        clf.fit(X_tr, y_tr)
        sig_vals = clf.predict_proba(X_lv)[:, 1]
    elif model_name == "Random_Forest":
        clf = RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_split=10,
                                     max_features="sqrt", random_state=SEED, n_jobs=-1)
        clf.fit(X_tr, y_tr)
        sig_vals = clf.predict_proba(X_lv)[:, 1]
    elif model_name == "Lasso_Regressor":
        reg = Lasso(alpha=1e-3, random_state=SEED, max_iter=2000)
        reg.fit(X_tr, r_tr)
        sig_vals = reg.predict(X_lv)
    elif model_name == "Decision_Tree_Reg":
        reg = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=SEED)
        reg.fit(X_tr, r_tr)
        sig_vals = reg.predict(X_lv)
    elif model_name == "PyTorch_LSTM_Reg":
        val_df = df.loc[(df.index > DATE_TRAIN_END) & (df.index <= "2024-12-31")]
        X_v = scaler.transform(val_df[feature_cols])
        splits_tmp = {
            "X_train": X_tr, "r_train": r_tr,
            "X_val": X_v,    "r_val": val_df["r_actual"].values,
            "X_test": X_lv,  "r_test": live_df["r_actual"].values,
        }
        pre_live = scaler.transform(df.loc[df.index <= last_hist_date, feature_cols].iloc[-9:])
        X_cat = np.vstack([pre_live, X_lv])
        r_cat = np.concatenate([np.zeros(9), live_df["r_actual"].values])
        seq_data = build_temporal_splits(splits_tmp, window=10, target_prefix="r")
        from dl_models import create_sequences
        X_lv_seq, _ = create_sequences(X_cat, r_cat, window=10)
        seq_data["X_te"] = X_lv_seq
        seq_data["y_te"] = live_df["r_actual"].values
        net = LSTMClassifier(len(feature_cols), hidden_dim=32, num_layers=2, dropout=0.3)
        _, rt, _ = train_and_eval_torch_model(net, seq_data, "PyTorch_LSTM_Reg", lr=5e-4, task="regression")
        sig_vals = rt["r_pred"]
    else:
        # PyTorch GRU (sequence sur les 10 derniers jours)
        val_df = df.loc[(df.index > DATE_TRAIN_END) & (df.index <= "2024-12-31")]
        X_v = scaler.transform(val_df[feature_cols])
        splits_tmp = {
            "X_train": X_tr, "y_train": y_tr,
            "X_val": X_v,    "y_val": val_df["target_direction"].values,
            "X_test": X_lv,  "y_test": live_df["target_direction"].values,
        }
        pre_live = scaler.transform(df.loc[df.index <= last_hist_date, feature_cols].iloc[-9:])
        X_cat = np.vstack([pre_live, X_lv])
        y_cat = np.concatenate([np.zeros(9), live_df["target_direction"].values])
        seq_data = build_temporal_splits(splits_tmp, window=10)
        from dl_models import create_sequences
        X_lv_seq, _ = create_sequences(X_cat, y_cat, window=10)
        seq_data["X_te"] = X_lv_seq
        seq_data["y_te"] = live_df["target_direction"].values
        net = GRUClassifier(len(feature_cols), hidden_dim=32, num_layers=2, dropout=0.3)
        _, rt, _ = train_and_eval_torch_model(net, seq_data, "PyTorch_GRU")
        sig_vals = rt["y_prob"]

    signal_col = f"pred_ret_{model_name}" if is_reg else f"prob_{model_name}"
    live_df[signal_col] = sig_vals
    n_sess = max(5, min(int(n_sessions), len(live_df)))
    paper_live = live_df.iloc[-n_sess:].copy()

    return _simulate_from_dataframe(
        paper_live, signal_col, use_risk_filter, theta_buy, sigma_target, var_limit,
        initial_capital, export_csv, is_regression=is_reg, min_expected_ret=min_expected_ret
    )
