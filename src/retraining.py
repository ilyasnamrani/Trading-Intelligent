"""
Module de Re-entrainement Periodique (Walk-Forward) & Registre des Modeles.
Permet de re-entrainer automatiquement les modeles (Classification, Regression et GARCH)
a chaque periode definie (par defaut : mensuelle = 21 seances de bourse) sur les
nouvelles donnees connues <= t, sans aucune fuite temporelle.
"""

import os
import sys
import json
import time
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from arch import arch_model
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))

from ml_models import SEED, make_logistic_regression
from dl_models import GRUClassifier, LSTMClassifier, create_sequences, set_seed
from strategy import generate_strategy_weights, generate_regression_strategy_weights
from backtest import run_simulation, compute_backtest_metrics, COST_NOMINAL

warnings.filterwarnings("ignore")

DEFAULT_RETRAIN_PERIOD = 21  # 21 seances = 1 mois boursier (compromis optimal)
RETRAIN_PERIOD_OPTIONS = {
    "Hebdomadaire (5 séances)": 5,
    "Mensuelle — Recommandée (21 séances)": 21,
    "Trimestrielle (63 séances)": 63,
}
RETRAIN_STRATEGY_OPTIONS = {
    "Hybride — Couche finale + Complet trimestriel (Recommandé)": "hybrid",
    "Rapide — Couche finale seule (Backbone gelé / Warm-Start)": "head_only",
    "Complet — Toutes les couches à neuf (Full Retrain)": "full",
}

REGISTRY_PATH = os.path.join("data", "processed", "model_registry.json")


def load_model_registry(registry_path: str = REGISTRY_PATH) -> dict:
    """Charge l'etat du registre de re-entrainement (ou cree une valeur par defaut)."""
    if os.path.exists(registry_path):
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "last_trained_date": "2022-12-31",
        "last_n_sessions": 1265,
        "retrain_period_days": DEFAULT_RETRAIN_PERIOD,
        "history": [],
    }


def save_model_registry(registry: dict, registry_path: str = REGISTRY_PATH) -> str:
    """Sauvegarde le registre horodate des cycles de re-entrainement."""
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
    return registry_path


def check_retraining_needed(
    latest_data_date: str,
    current_n_sessions: int,
    period_days: int = DEFAULT_RETRAIN_PERIOD,
    registry_path: str = REGISTRY_PATH,
) -> dict:
    """
    Verifie si le nombre de nouvelles seances accumulees depuis le dernier
    entrainement atteint la periode configuree.
    """
    reg = load_model_registry(registry_path)
    last_n = int(reg.get("last_n_sessions", current_n_sessions))
    new_sessions = max(0, int(current_n_sessions) - last_n)
    needs_retrain = new_sessions >= int(period_days)
    return {
        "needs_retrain": needs_retrain,
        "new_sessions": new_sessions,
        "period_days": int(period_days),
        "last_trained_date": reg.get("last_trained_date", "N/A"),
        "latest_data_date": str(latest_data_date),
        "registry": reg,
    }


def record_retraining_event(
    latest_data_date: str,
    current_n_sessions: int,
    period_days: int,
    models_retrained: list,
    source: str = "walk_forward_or_live",
    registry_path: str = REGISTRY_PATH,
) -> dict:
    """Enregistre un cycle de re-entrainement dans model_registry.json."""
    reg = load_model_registry(registry_path)
    event = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "trained_until": str(latest_data_date),
        "n_sessions": int(current_n_sessions),
        "period_days": int(period_days),
        "models": list(models_retrained),
        "source": source,
    }
    reg["last_trained_date"] = str(latest_data_date)
    reg["last_n_sessions"] = int(current_n_sessions)
    reg["retrain_period_days"] = int(period_days)
    reg.setdefault("history", []).append(event)
    save_model_registry(reg, registry_path)
    return reg


def _build_torch_net(n_feat: int, model_name: str):
    """Construit le modele PyTorch (LSTM ou GRU) avec architecture standard."""
    return (
        LSTMClassifier(n_feat, hidden_dim=32, num_layers=2, dropout=0.25)
        if "LSTM" in model_name
        else GRUClassifier(n_feat, hidden_dim=32, num_layers=2, dropout=0.25)
    )


def _predict_torch_sequences(net, X_hist: np.ndarray, X_block: np.ndarray, is_regression: bool, window: int = 10) -> np.ndarray:
    """Genere les predictions PyTorch sur X_block en utilisant les window-1 derniers pas de X_hist."""
    import torch
    X_cat = np.vstack([X_hist[-(window - 1):], X_block])
    y_dummy = np.zeros(len(X_cat), dtype=np.float32)
    X_blk_seq, _ = create_sequences(X_cat, y_dummy, window=window)
    net.eval()
    with torch.no_grad():
        raw = net(torch.tensor(X_blk_seq, dtype=torch.float32))
        return raw.numpy() if is_regression else torch.sigmoid(raw).numpy()


def _train_torch_model(
    X_hist: np.ndarray,
    y_hist: np.ndarray,
    model_name: str,
    is_regression: bool,
    window: int = 10,
    init_state: dict = None,
    head_only: bool = False,
):
    """
    Entraine (complet ou tete seule avec backbone gele en warm-start) un reseau
    PyTorch GRU/LSTM et retourne le modele entraine (avec best_state restaure).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    set_seed(SEED)
    n_feat = X_hist.shape[1]
    net = _build_torch_net(n_feat, model_name)
    if init_state is not None:
        net.load_state_dict({k: v.clone() for k, v in init_state.items()})

    if head_only:
        backbone = net.lstm if hasattr(net, "lstm") else net.gru
        for p in backbone.parameters():
            p.requires_grad = False
        for p in net.head.parameters():
            p.requires_grad = True
        # En mode rapide, on ajuste la tete sur les 252 dernieres seances recentes (~1 an)
        if len(X_hist) > 252 + window:
            X_hist = X_hist[-(252 + window):]
            y_hist = y_hist[-(252 + window):]
        trainable_params = [p for p in net.head.parameters() if p.requires_grad]
        max_epochs = 8
        lr = 2e-4 if is_regression else 3e-4
    else:
        trainable_params = list(net.parameters())
        max_epochs = 18
        lr = 5e-4 if is_regression else 1e-3

    X_seq, y_seq = create_sequences(X_hist, y_hist, window=window)
    if len(X_seq) < 20:
        return net

    split_v = max(10, int(len(X_seq) * 0.85))
    X_tr, y_tr = torch.tensor(X_seq[:split_v], dtype=torch.float32), torch.tensor(y_seq[:split_v], dtype=torch.float32)
    X_va, y_va = torch.tensor(X_seq[split_v:], dtype=torch.float32), torch.tensor(y_seq[split_v:], dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=False)
    criterion = nn.HuberLoss(delta=0.02) if is_regression else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-3)

    best_loss, best_state, patience = float("inf"), None, 0
    for _ in range(max_epochs):
        net.train()
        if head_only:
            # Garder les couches recurrentes gelees en mode eval (pas de dropout aleatoire)
            (net.lstm if hasattr(net, "lstm") else net.gru).eval()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            v_loss = criterion(net(X_va), y_va).item() if len(X_va) > 0 else 0.0
        if v_loss < best_loss - 1e-6:
            best_loss = v_loss
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 4:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    return net


def _fit_and_predict_torch_block(
    X_hist: np.ndarray,
    y_hist: np.ndarray,
    X_block: np.ndarray,
    model_name: str,
    is_regression: bool,
    window: int = 10,
) -> np.ndarray:
    """Entraine rapidement PyTorch GRU/LSTM sur l'historique passe et predit le bloc suivant."""
    X_seq, _ = create_sequences(X_hist, y_hist, window=window)
    if len(X_seq) < 20:
        return np.zeros(len(X_block)) if is_regression else np.full(len(X_block), 0.5)
    net = _train_torch_model(X_hist, y_hist, model_name, is_regression=is_regression, window=window)
    return _predict_torch_sequences(net, X_hist, X_block, is_regression=is_regression, window=window)


def _fit_and_predict_block(
    X_hist_raw: pd.DataFrame,
    y_hist: np.ndarray,
    r_hist: np.ndarray,
    X_block_raw: pd.DataFrame,
    model_name: str,
    is_regression: bool,
) -> np.ndarray:
    """Ajuste StandardScaler + modele choisi sur le passe strict et predit le bloc."""
    scaler = StandardScaler()
    X_h = scaler.fit_transform(X_hist_raw.values)
    X_b = scaler.transform(X_block_raw.values)

    if is_regression:
        if "LSTM" in model_name or "GRU" in model_name:
            return _fit_and_predict_torch_block(X_h, r_hist, X_b, model_name, is_regression=True)
        if model_name == "Lasso_Regressor":
            m = Lasso(alpha=1e-3, random_state=SEED, max_iter=2000)
        elif model_name == "Decision_Tree_Reg":
            m = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20, random_state=SEED)
        else:
            from sklearn.linear_model import Ridge
            m = Ridge(alpha=100.0, random_state=SEED)
        m.fit(X_h, r_hist)
        return m.predict(X_b)

    if "GRU" in model_name or "LSTM" in model_name:
        return _fit_and_predict_torch_block(X_h, y_hist, X_b, model_name, is_regression=False)
    if model_name == "Random_Forest":
        m = RandomForestClassifier(n_estimators=120, max_depth=4, min_samples_split=10,
                                   max_features="sqrt", random_state=SEED, n_jobs=-1)
    else:
        m = make_logistic_regression("l2", C=0.1)
    m.fit(X_h, y_hist)
    return m.predict_proba(X_b)[:, 1]


def _estimate_block_garch(r_upto_block_end: pd.Series, hist_len: int, block_len: int) -> tuple:
    """
    Estime GARCH(1,1) Student-t uniquement jusqu'a la fin de l'historique (hist_len)
    puis filtre sur hist_len + block_len via .fix(params) sans fuite future.
    """
    r_hist = r_upto_block_end.iloc[:hist_len]
    try:
        am_h = arch_model(r_hist * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
        res_h = am_h.fit(disp="off", show_warning=False)
        nu = max(float(res_h.params["nu"]), 2.1)
        mu = float(res_h.params["mu"]) / 100.0
        am_all = arch_model(r_upto_block_end * 100.0, mean="Constant", vol="Garch", p=1, q=1, dist="t")
        res_all = am_all.fix(res_h.params)
        sig = (res_all.conditional_volatility / 100.0).iloc[-block_len:].values
        q_05 = sp_stats.t.ppf(0.05, df=nu)
        v95 = -(mu + q_05 * sig)
        return sig, v95
    except Exception:
        vol_est = float(r_hist.iloc[-20:].std()) if len(r_hist) >= 20 else float(r_hist.std())
        vol_est = max(vol_est, 1e-4)
        return np.full(block_len, vol_est), np.full(block_len, 1.645 * vol_est)


def run_walk_forward_retraining(
    feat_df: pd.DataFrame,
    feature_cols: list,
    eval_dates: pd.DatetimeIndex,
    model_name: str,
    is_regression: bool = False,
    period_days: int = DEFAULT_RETRAIN_PERIOD,
    window_mode: str = "expanding",
    sliding_window_size: int = 756,
    retrain_strategy: str = "full",
    theta_buy: float = 0.49,
    min_expected_ret: float = 0.0002,
    use_risk_filter: bool = True,
    sigma_target: float = 0.02,
    var_limit: float = 0.045,
    cost_per_side: float = COST_NOMINAL,
) -> dict:
    """
    Compare rigoureusement sur `eval_dates` (ex: Test Gele) :
      1. Modele Fige (entraine une seule fois avant eval_dates[0])
      2. Modele Re-entraine periodiquement tous les `period_days` (ex: 21 seances)
         selon `retrain_strategy` :
           - 'full'      : toutes les couches re-entrainees de zero a chaque cycle
           - 'head_only' : backbone PyTorch gele (avec StandardScaler initial) + fine-tuning de la tete
           - 'hybrid'    : tete fine-tunee a chaque cycle + re-entrainement complet tous les ~63 jours
    """
    t0 = time.time()
    eval_start = eval_dates[0]
    base_df = feat_df.loc[feat_df.index <= eval_dates[-1]].copy()
    pre_eval = base_df.loc[base_df.index < eval_start]
    eval_df = base_df.loc[eval_dates].copy()

    if len(pre_eval) < 60 or len(eval_df) < 5:
        raise ValueError("Historique insuffisant pour executer la simulation Walk-Forward.")

    is_torch_model = ("GRU" in model_name or "LSTM" in model_name)

    # 1. Modele Fige (entraine une seule fois avant eval_start)
    X_pre = pre_eval[feature_cols]
    y_pre = pre_eval["target_direction"].values
    r_pre = pre_eval["target"].values
    if is_torch_model:
        active_scaler = StandardScaler()
        X_pre_sc = active_scaler.fit_transform(X_pre.values)
        X_eval_sc = active_scaler.transform(eval_df[feature_cols].values)
        target_pre = r_pre if is_regression else y_pre
        init_net = _train_torch_model(X_pre_sc, target_pre, model_name, is_regression=is_regression)
        fixed_preds = _predict_torch_sequences(init_net, X_pre_sc, X_eval_sc, is_regression=is_regression)
        active_state = {k: v.clone() for k, v in init_net.state_dict().items()}
    else:
        active_scaler = None
        active_state = None
        fixed_preds = _fit_and_predict_block(
            X_pre, y_pre, r_pre, eval_df[feature_cols], model_name, is_regression=is_regression
        )
    sig_fix_blk, var_fix_blk = _estimate_block_garch(base_df["r_qqq"], len(pre_eval), len(eval_df))

    # 2. Modele Re-entraine Periodiquement (tous les `period_days` jours)
    wf_preds = np.zeros(len(eval_df))
    wf_sigma = np.zeros(len(eval_df))
    wf_var95 = np.zeros(len(eval_df))
    cycles = []

    period_days = max(5, int(period_days))
    full_every_cycles = max(2, round(63 / period_days))
    n_eval = len(eval_df)
    for cycle_idx, start_i in enumerate(range(0, n_eval, period_days)):
        end_i = min(start_i + period_days, n_eval)
        blk_dates = eval_df.index[start_i:end_i]
        cutoff_date = blk_dates[0]

        hist_df = base_df.loc[base_df.index < cutoff_date]
        if window_mode == "sliding" and len(hist_df) > sliding_window_size:
            hist_train = hist_df.iloc[-sliding_window_size:]
        else:
            hist_train = hist_df

        if is_torch_model and retrain_strategy in ("head_only", "hybrid"):
            do_full = (retrain_strategy == "hybrid" and cycle_idx > 0 and cycle_idx % full_every_cycles == 0)
            target_h = hist_train["target"].values if is_regression else hist_train["target_direction"].values
            if do_full:
                active_scaler = StandardScaler()
                X_h_sc = active_scaler.fit_transform(hist_train[feature_cols].values)
                X_b_sc = active_scaler.transform(eval_df.loc[blk_dates, feature_cols].values)
                net = _train_torch_model(X_h_sc, target_h, model_name, is_regression=is_regression, head_only=False)
                active_state = {k: v.clone() for k, v in net.state_dict().items()}
                preds_blk = _predict_torch_sequences(net, X_h_sc, X_b_sc, is_regression=is_regression)
                update_label = "Complet (toutes couches)"
            else:
                # Reutilise active_scaler pour preserver l'echelle des poids geles du backbone
                X_h_sc = active_scaler.transform(hist_train[feature_cols].values)
                X_b_sc = active_scaler.transform(eval_df.loc[blk_dates, feature_cols].values)
                net = _train_torch_model(
                    X_h_sc, target_h, model_name, is_regression=is_regression,
                    init_state=active_state, head_only=True
                )
                active_state = {k: v.clone() for k, v in net.state_dict().items()}
                preds_blk = _predict_torch_sequences(net, X_h_sc, X_b_sc, is_regression=is_regression)
                update_label = "Rapide (tête seule, backbone gelé)"
        else:
            preds_blk = _fit_and_predict_block(
                hist_train[feature_cols],
                hist_train["target_direction"].values,
                hist_train["target"].values,
                eval_df.loc[blk_dates, feature_cols],
                model_name,
                is_regression=is_regression,
            )
            update_label = "Complet (toutes couches)" if is_torch_model else "Complet (tabulaire)"

        sig_blk, var_blk = _estimate_block_garch(
            base_df.loc[base_df.index <= blk_dates[-1], "r_qqq"],
            len(hist_df),
            len(blk_dates),
        )

        wf_preds[start_i:end_i] = preds_blk
        wf_sigma[start_i:end_i] = sig_blk
        wf_var95[start_i:end_i] = var_blk

        if is_regression:
            blk_metric = float(np.sqrt(mean_squared_error(eval_df.loc[blk_dates, "target"].values, preds_blk)) * 100.0)
            metric_lbl = "RMSE_bloc_%"
        else:
            blk_metric = float(accuracy_score(eval_df.loc[blk_dates, "target_direction"].values, (preds_blk >= 0.5).astype(int)) * 100.0)
            metric_lbl = "Hit_Ratio_bloc_%"

        cycles.append({
            "Cycle": len(cycles) + 1,
            "Debut_Bloc": blk_dates[0].strftime("%Y-%m-%d"),
            "Fin_Bloc": blk_dates[-1].strftime("%Y-%m-%d"),
            "Type_Maj": update_label,
            "Seances_Train": len(hist_train),
            "Seances_Test_Bloc": len(blk_dates),
            metric_lbl: round(blk_metric, 3),
        })

    # Construction des DataFrames de backtest
    eval_fix_df = pd.DataFrame({
        "r_actual": eval_df["target"].values,
        "sigma_pred": sig_fix_blk,
        "var_95": var_fix_blk,
        "signal_val": fixed_preds,
    }, index=eval_dates)

    eval_wf_df = pd.DataFrame({
        "r_actual": eval_df["target"].values,
        "sigma_pred": wf_sigma,
        "var_95": wf_var95,
        "signal_val": wf_preds,
    }, index=eval_dates)

    if is_regression:
        w_fix = generate_regression_strategy_weights(
            eval_fix_df, "signal_val", use_risk_filter=use_risk_filter,
            min_expected_ret=min_expected_ret, sigma_target=sigma_target, var_limit=var_limit
        )
        w_wf = generate_regression_strategy_weights(
            eval_wf_df, "signal_val", use_risk_filter=use_risk_filter,
            min_expected_ret=min_expected_ret, sigma_target=sigma_target, var_limit=var_limit
        )
        r_true = eval_df["target"].values
        stat_fix = {
            "RMSE_%": round(float(np.sqrt(mean_squared_error(r_true, fixed_preds)) * 100.0), 4),
            "Hit_Ratio_%": round(float(np.mean((fixed_preds > 0) == (r_true > 0)) * 100.0), 2),
        }
        stat_wf = {
            "RMSE_%": round(float(np.sqrt(mean_squared_error(r_true, wf_preds)) * 100.0), 4),
            "Hit_Ratio_%": round(float(np.mean((wf_preds > 0) == (r_true > 0)) * 100.0), 2),
        }
    else:
        w_fix = generate_strategy_weights(
            eval_fix_df, "signal_val", use_risk_filter=use_risk_filter,
            theta_buy=theta_buy, sigma_target=sigma_target, var_limit=var_limit
        )
        w_wf = generate_strategy_weights(
            eval_wf_df, "signal_val", use_risk_filter=use_risk_filter,
            theta_buy=theta_buy, sigma_target=sigma_target, var_limit=var_limit
        )
        y_true = eval_df["target_direction"].values
        stat_fix = {
            "Hit_Ratio_%": round(float(accuracy_score(y_true, (fixed_preds >= 0.5).astype(int)) * 100.0), 2),
        }
        stat_wf = {
            "Hit_Ratio_%": round(float(accuracy_score(y_true, (wf_preds >= 0.5).astype(int)) * 100.0), 2),
        }

    sim_fix, _ = run_simulation(eval_fix_df, w_fix, cost_per_side=cost_per_side, strategy_name=f"{model_name} (Figé)")
    sim_wf, _ = run_simulation(eval_wf_df, w_wf, cost_per_side=cost_per_side, strategy_name=f"{model_name} (Ré-entraîné /{period_days}j)")

    m_fix = compute_backtest_metrics(sim_fix, f"{model_name} (Figé)")
    m_wf = compute_backtest_metrics(sim_wf, f"{model_name} (Ré-entraîné /{period_days}j)")
    m_fix.update(stat_fix)
    m_wf.update(stat_wf)

    return {
        "metrics_table": pd.DataFrame([m_fix, m_wf]),
        "equity_df": pd.DataFrame({
            f"{model_name} — Ré-entraîné (/{period_days}j)": sim_wf["equity"],
            f"{model_name} — Modèle Figé": sim_fix["equity"],
        }, index=eval_dates),
        "cycles_df": pd.DataFrame(cycles),
        "n_cycles": len(cycles),
        "elapsed_s": round(time.time() - t0, 2),
    }
