"""
Module d'ingestion, d'audit, de risque et de modelisation sur donnees personnalisees.
Permet a l'utilisateur de deposer son propre fichier CSV/Excel (Date + Close au minimum,
ou OHLCV complet, avec benchmark et/ou attributs personnalises optionnels).
"""

import io
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from arch import arch_model
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))

from data import audit_quality, clean_data, save_audit_record
from risk import test_arch_effect
from ml_models import (
    compute_rsi,
    compute_macd,
    get_tuned_ml_models,
    get_tuned_ml_regressors,
    score_predictions,
    compute_regression_metrics,
    SEED,
)
from dl_models import run_dl_benchmark, run_dl_regression_benchmark

warnings.filterwarnings("ignore")

MIN_SESSIONS_REQUIRED = 120


def load_uploaded_dataframe(file_obj, filename: str = "custom.csv") -> pd.DataFrame:
    """
    Lit un fichier CSV (detection automatique du separateur) ou Excel (.xlsx/.xls)
    depose par l'utilisateur sans modifier les fichiers geles du projet.
    """
    ext = os.path.splitext(filename.lower())[1]
    if ext in (".xlsx", ".xls"):
        try:
            return pd.read_excel(file_obj)
        except ImportError as exc:
            raise ImportError(
                "La lecture Excel necessite le package 'openpyxl'. "
                "Exportez votre fichier en CSV ou installez openpyxl."
            ) from exc

    raw_bytes = file_obj.read() if hasattr(file_obj, "read") else open(file_obj, "rb").read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    for sep in (None, ",", ";", "\t"):
        try:
            kwargs = {"sep": sep, "engine": "python"} if sep is None else {"sep": sep}
            df = pd.read_csv(io.BytesIO(raw_bytes), **kwargs)
            if df.shape[1] >= 2:
                return df
        except Exception:
            continue

    return pd.read_csv(io.BytesIO(raw_bytes))


def detect_ohlcv_columns(df: pd.DataFrame) -> dict:
    """
    Identifie automatiquement les colonnes candidates Date, Close, Open, High, Low, Volume.
    """
    cols = list(df.columns)
    lower_map = {str(c).strip().lower(): c for c in cols}

    def find_first(candidates):
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for lc, orig in lower_map.items():
            if any(cand in lc for cand in candidates):
                return orig
        return None

    date_col = find_first(["date", "datetime", "timestamp", "time", "seance", "jour"])
    if date_col is None and len(cols) > 0:
        date_col = cols[0]

    close_col = find_first(["adj close", "adj_close", "close", "cloture", "prix", "price", "last", "valeur"])
    if close_col is None:
        num_cols = [c for c in cols if c != date_col and pd.api.types.is_numeric_dtype(df[c])]
        close_col = num_cols[0] if num_cols else (cols[1] if len(cols) > 1 else None)

    return {
        "date": date_col,
        "close": close_col,
        "open": find_first(["open", "ouverture"]),
        "high": find_first(["high", "haut", "max"]),
        "low": find_first(["low", "bas", "min"]),
        "volume": find_first(["volume", "vol", "qty"]),
    }


def prepare_custom_ohlcv(
    raw_df: pd.DataFrame,
    date_col: str,
    close_col: str,
    open_col: str = None,
    high_col: str = None,
    low_col: str = None,
    volume_col: str = None,
    extra_cols: list = None,
    asset_name: str = "CUSTOM",
) -> tuple:
    """
    Normalise un DataFrame utilisateur en format OHLCV (+ attributs optionnels),
    execute l'audit qualite D02, nettoie les donnees et retourne (df_clean, audit_report).
    """
    if date_col not in raw_df.columns or close_col not in raw_df.columns:
        raise ValueError("Les colonnes Date et Prix de cloture selectionnees sont introuvables.")

    work = pd.DataFrame()
    parsed_dates = pd.to_datetime(raw_df[date_col], errors="coerce")
    work["Date"] = parsed_dates
    work["Close"] = pd.to_numeric(raw_df[close_col], errors="coerce")

    optional_map = {"Open": open_col, "High": high_col, "Low": low_col, "Volume": volume_col}
    for std_name, src_col in optional_map.items():
        if src_col and src_col in raw_df.columns:
            work[std_name] = pd.to_numeric(raw_df[src_col], errors="coerce")

    kept_extras = []
    if extra_cols:
        for col in extra_cols:
            if col in raw_df.columns and col not in {date_col, close_col, open_col, high_col, low_col, volume_col}:
                work[f"ext_{col}"] = pd.to_numeric(raw_df[col], errors="coerce")
                kept_extras.append(f"ext_{col}")

    work = work.dropna(subset=["Date", "Close"]).copy()
    work = work[work["Close"] > 0].copy()
    if len(work) < MIN_SESSIONS_REQUIRED:
        raise ValueError(
            f"Jeu de donnees insuffisant ({len(work)} seances valides). "
            f"Minimum requis : {MIN_SESSIONS_REQUIRED} seances."
        )

    work = work.set_index("Date")
    if getattr(work.index, "tz", None) is not None:
        work.index = work.index.tz_localize(None)

    audit_rep = audit_quality(work, asset_name)
    cleaned = clean_data(work, asset_name)
    return cleaned, audit_rep, kept_extras


def _fit_custom_garch(r_series: pd.Series, train_end: pd.Timestamp) -> tuple:
    """
    Ajuste GARCH(1,1) Student-t STRICTEMENT sur Train, puis filtre la serie
    complete sans re-estimation sur le futur (zero fuite temporelle).
    """
    r_clean = r_series.dropna()
    r_train = r_clean.loc[:train_end]

    try:
        am_train = arch_model(r_train * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
        res_train = am_train.fit(disp="off", show_warning=False)
        nu = max(float(res_train.params["nu"]), 2.1)
        mu = float(res_train.params["mu"]) / 100.0

        am_full = arch_model(r_clean * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
        res_full = am_full.fix(res_train.params)
        sigma_pred = (res_full.conditional_volatility / 100.0).reindex(r_series.index)
        sigma_pred = sigma_pred.fillna(r_series.rolling(20).std()).bfill()

        q_05 = sp_stats.t.ppf(0.05, df=nu)
        q_01 = sp_stats.t.ppf(0.01, df=nu)
        pdf_05 = sp_stats.t.pdf(q_05, df=nu)
        pdf_01 = sp_stats.t.pdf(q_01, df=nu)
        es_factor_05 = -(pdf_05 / 0.05) * ((nu + q_05 ** 2) / (nu - 1.0))

        var_95 = -(mu + q_05 * sigma_pred)
        var_99 = -(mu + q_01 * sigma_pred)
        es_95 = -(mu + es_factor_05 * sigma_pred)

        garch_meta = {
            "dist": "Student-t",
            "nu": nu,
            "omega": float(res_train.params["omega"]),
            "alpha": float(res_train.params["alpha[1]"]),
            "beta": float(res_train.params["beta[1]"]),
            "bic": float(res_train.bic),
            "fallback": False,
        }
    except Exception:
        vol_roll = r_series.rolling(20, min_periods=5).std().bfill()
        sigma_pred = vol_roll.clip(lower=1e-4)
        var_95 = 1.645 * sigma_pred
        var_99 = 2.326 * sigma_pred
        es_95 = 2.063 * sigma_pred
        garch_meta = {"dist": "Volatilite realisee (repli)", "nu": np.nan, "fallback": True}

    garch_df = pd.DataFrame({
        "sigma_pred": sigma_pred.values,
        "var_95": var_95.values,
        "var_99": var_99.values,
        "es_95": es_95.values,
    }, index=r_series.index)

    try:
        arch_rep = test_arch_effect(r_train)
    except Exception:
        arch_rep = {"effet_arch": False, "lm_pvalue": 1.0, "lb_pvalue_20": 1.0}

    return garch_df, arch_rep, garch_meta


def build_custom_features_and_risk(
    asset_df: pd.DataFrame,
    bench_df: pd.DataFrame = None,
    extra_cols: list = None,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    asset_name: str = "CUSTOM",
    bench_name: str = "Aucun",
) -> dict:
    """
    Construit le dataset d'entrainement, les mesures de risque GARCH(1,1) sans fuite
    et les fenetres chronologiques Train / Val / Test sur les donnees personnalisees.
    """
    df = pd.DataFrame(index=asset_df.index)
    df["close_qqq"] = asset_df["Close"]
    df["r_qqq"] = np.log(df["close_qqq"] / df["close_qqq"].shift(1))
    df["r_qqq_lag1"] = df["r_qqq"].shift(1)
    df["r_qqq_lag2"] = df["r_qqq"].shift(2)
    df["r_qqq_lag5"] = df["r_qqq"].shift(5)
    df["vol_20"] = df["r_qqq"].rolling(window=20).std()
    df["rsi_14"] = compute_rsi(df["close_qqq"], window=14)
    df["sma_ratio"] = df["close_qqq"] / df["close_qqq"].rolling(20).mean() - 1.0
    _, _, macd_h = compute_macd(df["close_qqq"])
    df["macd_diff"] = macd_h

    feature_cols = [
        "r_qqq", "r_qqq_lag1", "r_qqq_lag2", "r_qqq_lag5",
        "vol_20", "rsi_14", "sma_ratio", "macd_diff",
    ]

    has_benchmark = False
    if bench_df is not None and not bench_df.empty:
        overlap_start = max(df.index.min(), bench_df.index.min())
        overlap_end = min(df.index.max(), bench_df.index.max())
        if overlap_start < overlap_end:
            aligned_bench = bench_df["Close"].reindex(df.index, method="ffill").bfill()
            if aligned_bench.notnull().all() and (aligned_bench > 0).all() and aligned_bench.nunique() > 5:
                df["close_spy"] = aligned_bench
                df["r_spy"] = np.log(df["close_spy"] / df["close_spy"].shift(1))
                df["r_spy_lag1"] = df["r_spy"].shift(1)
                feature_cols.extend(["r_spy", "r_spy_lag1"])
                has_benchmark = True

    if extra_cols:
        for col in extra_cols:
            if col in asset_df.columns:
                df[col] = asset_df[col].ffill(limit=1)
                feature_cols.append(col)

    df["target"] = df["r_qqq"].shift(-1)
    df["target_direction"] = (df["target"] > 0).astype(int)

    df_valid = df.dropna(subset=[c for c in feature_cols if c != "garch_vol"] + ["target"]).copy()
    if len(df_valid) < 90:
        raise ValueError(
            f"Apres calcul des indicateurs (20j), il reste seulement {len(df_valid)} seances. "
            "Fournissez au moins 120 seances."
        )

    n = len(df_valid)
    n_train = max(50, int(n * train_ratio))
    n_val = max(20, int(n * val_ratio))
    if n_train + n_val >= n - 15:
        n_train = int(n * 0.60)
        n_val = int(n * 0.20)

    train_end = df_valid.index[n_train - 1]
    val_end = df_valid.index[n_train + n_val - 1]

    garch_df, arch_rep, garch_meta = _fit_custom_garch(df_valid["r_qqq"], train_end=train_end)
    df_valid["garch_vol"] = garch_df["sigma_pred"].reindex(df_valid.index).fillna(df_valid["vol_20"])
    feature_cols.append("garch_vol")

    train_mask = df_valid.index <= train_end
    val_mask = (df_valid.index > train_end) & (df_valid.index <= val_end)
    test_mask = df_valid.index > val_end

    X = df_valid[feature_cols]
    y = df_valid["target_direction"]
    r_target = df_valid["target"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X[train_mask])
    X_val_s = scaler.transform(X[val_mask])
    X_test_s = scaler.transform(X[test_mask])

    splits = {
        "X_train": X_train_s, "y_train": y[train_mask].values, "r_train": r_target[train_mask].values, "idx_train": X[train_mask].index,
        "X_val":   X_val_s,   "y_val":   y[val_mask].values,   "r_val":   r_target[val_mask].values,   "idx_val":   X[val_mask].index,
        "X_test":  X_test_s,  "y_test":  y[test_mask].values,  "r_test":  r_target[test_mask].values,  "idx_test":  X[test_mask].index,
        "scaler": scaler,
        "raw_X": X,
    }

    return {
        "feat_df": df_valid,
        "garch_df": garch_df.loc[df_valid.index],
        "arch_report": arch_rep,
        "garch_meta": garch_meta,
        "splits": splits,
        "feature_cols": feature_cols,
        "has_benchmark": has_benchmark,
        "asset_name": asset_name,
        "bench_name": bench_name if has_benchmark else "Aucun",
        "split_dates": {
            "train_start": df_valid.index[0].strftime("%Y-%m-%d"),
            "train_end": train_end.strftime("%Y-%m-%d"),
            "val_end": val_end.strftime("%Y-%m-%d"),
            "test_end": df_valid.index[-1].strftime("%Y-%m-%d"),
        },
    }


def _evaluate_custom_classification(splits: dict, include_dl: bool = True) -> tuple:
    """Execute le benchmark Classification sur les donnees personnalisees."""
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_v,  y_v  = splits["X_val"],   splits["y_val"]
    X_te, y_te = splits["X_test"],  splits["y_test"]

    maj_class = int(y_tr.mean() >= 0.5)
    base_v = score_predictions(y_v, np.full_like(y_v, maj_class), np.full_like(y_v, 0.5, dtype=float),
                               "Baseline_Majoritaire", "Baseline", 0.001, 0.001)
    base_te = score_predictions(y_te, np.full_like(y_te, maj_class), np.full_like(y_te, 0.5, dtype=float),
                                "Baseline_Majoritaire", "Baseline", 0.001, 0.001)

    val_metrics, test_metrics, cache = [base_v], [base_te], {}
    ml_models = get_tuned_ml_models(splits)
    for name, (family, model) in ml_models.items():
        model.fit(X_tr, y_tr)
        yp_v = model.predict(X_v)
        pr_v = model.predict_proba(X_v)[:, 1] if hasattr(model, "predict_proba") else yp_v.astype(float)
        yp_te = model.predict(X_te)
        pr_te = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else yp_te.astype(float)

        rv = score_predictions(y_v, yp_v, pr_v, name, family, 0.01, 0.01)
        rt = score_predictions(y_te, yp_te, pr_te, name, family, 0.01, 0.01)
        val_metrics.append(rv)
        test_metrics.append(rt)
        cache[name] = {"val": rv, "test": rt}

    if include_dl and len(X_tr) >= 30 and len(X_v) >= 10 and len(X_te) >= 10:
        dl_val, dl_test, dl_cache = run_dl_benchmark(splits, window=min(10, len(X_tr) // 3))
        val_metrics.extend(dl_val)
        test_metrics.extend(dl_test)
        cache.update(dl_cache)

    df_val = pd.DataFrame(val_metrics).drop(columns=["y_pred", "y_prob"]).sort_values("Accuracy_%", ascending=False).reset_index(drop=True)
    df_test = pd.DataFrame(test_metrics).drop(columns=["y_pred", "y_prob"]).sort_values("Accuracy_%", ascending=False).reset_index(drop=True)

    val_exp = pd.DataFrame(index=splits["idx_val"])
    val_exp["split"] = "val"
    val_exp["r_actual"] = splits["r_val"]
    val_exp["target_direction"] = splits["y_val"]
    test_exp = pd.DataFrame(index=splits["idx_test"])
    test_exp["split"] = "test"
    test_exp["r_actual"] = splits["r_test"]
    test_exp["target_direction"] = splits["y_test"]
    for name, res in cache.items():
        val_exp[f"pred_{name}"] = res["val"]["y_pred"]
        val_exp[f"prob_{name}"] = res["val"]["y_prob"]
        test_exp[f"pred_{name}"] = res["test"]["y_pred"]
        test_exp[f"prob_{name}"] = res["test"]["y_prob"]

    champions = [m for m in df_val["Modele"].tolist() if m != "Baseline_Majoritaire"][:3]
    return df_val, df_test, pd.concat([val_exp, test_exp]), champions


def _evaluate_custom_regression(splits: dict, include_dl: bool = True) -> tuple:
    """Execute le benchmark Non-Classifiant (Regression) sur les donnees personnalisees."""
    X_tr, r_tr = splits["X_train"], splits["r_train"]
    X_v,  r_v  = splits["X_val"],   splits["r_val"]
    X_te, r_te = splits["X_test"],  splits["r_test"]

    mean_tr = float(np.mean(r_tr))
    base_v = compute_regression_metrics(r_v, np.full_like(r_v, mean_tr, dtype=float), "Baseline_Moyenne_Train", "Baseline", 0.001, 0.001)
    base_te = compute_regression_metrics(r_te, np.full_like(r_te, mean_tr, dtype=float), "Baseline_Moyenne_Train", "Baseline", 0.001, 0.001)

    val_metrics, test_metrics = [base_v], [base_te]
    cache = {"Baseline_Moyenne_Train": {"val": base_v, "test": base_te}}

    ml_regs = get_tuned_ml_regressors(splits)
    for name, (family, model) in ml_regs.items():
        model.fit(X_tr, r_tr)
        rp_v = model.predict(X_v)
        rp_te = model.predict(X_te)
        rv = compute_regression_metrics(r_v, rp_v, name, family, 0.01, 0.01)
        rt = compute_regression_metrics(r_te, rp_te, name, family, 0.01, 0.01)
        val_metrics.append(rv)
        test_metrics.append(rt)
        cache[name] = {"val": rv, "test": rt}

    if include_dl and len(X_tr) >= 30 and len(X_v) >= 10 and len(X_te) >= 10:
        dl_val, dl_test, dl_cache = run_dl_regression_benchmark(splits, window=min(10, len(X_tr) // 3))
        val_metrics.extend(dl_val)
        test_metrics.extend(dl_test)
        cache.update(dl_cache)

    df_val = pd.DataFrame(val_metrics).drop(columns=["r_pred"]).sort_values("RMSE", ascending=True).reset_index(drop=True)
    df_test = pd.DataFrame(test_metrics).drop(columns=["r_pred"]).sort_values("RMSE", ascending=True).reset_index(drop=True)

    val_exp = pd.DataFrame(index=splits["idx_val"])
    val_exp["split"] = "val"
    val_exp["r_actual"] = splits["r_val"]
    val_exp["target_direction"] = splits["y_val"]
    test_exp = pd.DataFrame(index=splits["idx_test"])
    test_exp["split"] = "test"
    test_exp["r_actual"] = splits["r_test"]
    test_exp["target_direction"] = splits["y_test"]
    for name, res in cache.items():
        val_exp[f"pred_ret_{name}"] = res["val"]["r_pred"]
        test_exp[f"pred_ret_{name}"] = res["test"]["r_pred"]

    champions = [m for m in df_val["Modele"].tolist() if m != "Baseline_Moyenne_Train"][:3]
    return df_val, df_test, pd.concat([val_exp, test_exp]), champions


def run_custom_pipeline(
    raw_asset_df: pd.DataFrame,
    mapping: dict,
    raw_bench_df: pd.DataFrame = None,
    bench_mapping: dict = None,
    extra_cols: list = None,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    include_dl: bool = True,
    asset_name: str = "CUSTOM",
    bench_name: str = "Aucun",
    log_audit: bool = True,
) -> dict:
    """
    Point d'entree complet pour les donnees personnalisees :
      1. Audit & Nettoyage D02
      2. Feature Engineering adaptatif + GARCH(1,1) Student-t D04
      3. Benchmarks Classification + Regression D05 & selection des 3 champions de chaque
    """
    asset_clean, rep_asset, kept_extras = prepare_custom_ohlcv(
        raw_asset_df,
        date_col=mapping["date"],
        close_col=mapping["close"],
        open_col=mapping.get("open"),
        high_col=mapping.get("high"),
        low_col=mapping.get("low"),
        volume_col=mapping.get("volume"),
        extra_cols=extra_cols,
        asset_name=asset_name,
    )

    bench_clean = None
    audit_reports = {asset_name: rep_asset}
    if raw_bench_df is not None and bench_mapping is not None:
        bench_clean, rep_bench, _ = prepare_custom_ohlcv(
            raw_bench_df,
            date_col=bench_mapping["date"],
            close_col=bench_mapping["close"],
            open_col=bench_mapping.get("open"),
            high_col=bench_mapping.get("high"),
            low_col=bench_mapping.get("low"),
            volume_col=bench_mapping.get("volume"),
            asset_name=bench_name,
        )
        audit_reports[bench_name] = rep_bench

    if log_audit:
        save_audit_record(audit_reports, source="streamlit_custom_upload")

    bundle = build_custom_features_and_risk(
        asset_clean,
        bench_df=bench_clean,
        extra_cols=kept_extras,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        asset_name=asset_name,
        bench_name=bench_name,
    )

    cls_val, cls_test, ml_df, cls_champions = _evaluate_custom_classification(bundle["splits"], include_dl=include_dl)
    reg_val, reg_test, ml_reg_df, reg_champions = _evaluate_custom_regression(bundle["splits"], include_dl=include_dl)

    bundle.update({
        "raw_asset": asset_clean,
        "raw_bench": bench_clean,
        "audit_reports": audit_reports,
        "cls_val": cls_val,
        "cls_test": cls_test,
        "reg_val": reg_val,
        "reg_test": reg_test,
        "ml_df": ml_df,
        "ml_reg_df": ml_reg_df,
        "cls_champions": cls_champions,
        "reg_champions": reg_champions,
    })
    return bundle
