"""
D06 - Moteur de Backtesting & Simulation de Portefeuille
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Conformite stricte au cahier des charges :
  - Capital initial : 100 000 USD virtuels
  - Operations : Long / Cash uniquement (0 <= w_t <= 1, sans short ni levier)
  - Horodatage : Decision a t, execution a l'ouverture t+1 (sur r_actual = r_{t+1})
  - Couts de transaction :
      * Scenario nominal : 0.05% frais + 0.05% glissement = 0.10% par cote
      * Scenario sensibilite : couts doubles = 0.20% par cote
  - Experience distinctive B01 :
      Comparer les performances en regime de faible volatilite vs forte
      volatilite (detecte sans fuite temporelle sur la volatilite passee).
  - Exports :
      * data/processed/trade_journal.csv
      * reports/figures/D06_backtest_comparatif.png
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from strategy import generate_strategy_weights, calibrate_strategy_on_validation

warnings.filterwarnings("ignore")

FEATURES_PATH  = os.path.join("data", "processed", "features.csv")
GARCH_PATH     = os.path.join("data", "processed", "garch_volatility.csv")
ML_PREDS_PATH  = os.path.join("data", "processed", "ml_predictions.csv")
JOURNAL_PATH   = os.path.join("data", "processed", "trade_journal.csv")
FIGURES_DIR    = os.path.join("reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

INITIAL_CAPITAL = 100_000.0
COST_NOMINAL    = 0.0010   # 0.05% frais + 0.05% glissement = 0.10% par cote
COST_DOUBLED    = 0.0020   # Scenario sensibilite : 0.20% par cote
RF_ANNUAL       = 0.0      # Hypothese taux sans risque = 0% (exces pur sur cash)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MOTEUR DE SIMULATION DE PORTEFEUILLE
# ═══════════════════════════════════════════════════════════════════════════════

def run_simulation(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
    cost_per_side: float = COST_NOMINAL,
    strategy_name: str = "Strategie",
) -> tuple:
    """
    Simule l'evolution quotidienne d'un portefeuille de 100 000 USD.
    w_t est decide apres cloture t et applique au rendement de t+1 (r_actual).
    """
    w = np.clip(weights_df["weight"].values, 0.0, 1.0)
    r_simple = np.exp(df["r_actual"].values) - 1.0
    dates = df.index

    capital = initial_capital
    prev_w = 0.0

    equity_curve = np.zeros(len(df))
    port_returns = np.zeros(len(df))
    daily_fees   = np.zeros(len(df))
    turnovers    = np.zeros(len(df))
    journal_rows = []

    for i in range(len(df)):
        target_w = float(w[i])
        dw = abs(target_w - prev_w)
        fee = capital * dw * cost_per_side
        capital_after_fee = capital - fee

        gross_ret = target_w * float(r_simple[i])
        new_capital = capital_after_fee * (1.0 + gross_ret)
        net_ret = (new_capital / capital) - 1.0 if capital > 0 else 0.0

        equity_curve[i] = new_capital
        port_returns[i] = net_ret
        daily_fees[i]   = fee
        turnovers[i]    = dw

        if dw > 1e-4 or i == 0:
            action = "ACHAT" if target_w > prev_w else ("VENTE" if target_w < prev_w else "MAINTIEN")
            journal_rows.append({
                "date": dates[i].strftime("%Y-%m-%d"),
                "strategie": strategy_name,
                "action": action,
                "poids_precedent_%": round(prev_w * 100, 2),
                "poids_cible_%": round(target_w * 100, 2),
                "frais_USD": round(fee, 2),
                "rendement_jour_%": round(net_ret * 100, 4),
                "capital_USD": round(new_capital, 2),
                "motif": weights_df["reason"].iloc[i],
            })

        capital = new_capital
        prev_w = target_w

    sim_df = pd.DataFrame({
        "equity": equity_curve,
        "ret": port_returns,
        "weight": w,
        "fee": daily_fees,
        "turnover": turnovers,
    }, index=dates)

    journal_df = pd.DataFrame(journal_rows)
    return sim_df, journal_df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. METRIQUES FINANCIERES OBLIGATOIRES
# ═══════════════════════════════════════════════════════════════════════════════

def compute_backtest_metrics(sim_df: pd.DataFrame, name: str, initial_capital: float = INITIAL_CAPITAL) -> dict:
    """Calcule l'ensemble des metriques exigees par le cahier des charges."""
    rets = sim_df["ret"].values
    eq   = sim_df["equity"].values
    n_days = len(rets)

    final_cap = float(eq[-1])
    total_ret = (final_cap / initial_capital - 1.0) * 100.0
    ann_ret   = ((final_cap / initial_capital) ** (252.0 / max(n_days, 1)) - 1.0) * 100.0
    ann_vol   = float(np.std(rets, ddof=1) * np.sqrt(252.0) * 100.0) if n_days > 1 else 0.0

    rf_daily = RF_ANNUAL / 252.0
    excess = rets - rf_daily
    std_d = np.std(excess, ddof=1) if n_days > 1 else 0.0
    sharpe = float((np.mean(excess) / std_d) * np.sqrt(252.0)) if std_d > 1e-12 else 0.0

    # Drawdown maximal
    running_max = np.maximum.accumulate(np.insert(eq, 0, initial_capital))[1:]
    drawdowns = (eq / running_max - 1.0) * 100.0
    max_dd = float(np.min(drawdowns))

    # Risque extreme du portefeuille (Perte max, VaR 95%, ES 95%)
    worst_day = float(np.min(rets) * 100.0)
    var_95 = float(-np.percentile(rets, 5) * 100.0)
    tail = rets[rets <= np.percentile(rets, 5)]
    es_95 = float(-np.mean(tail) * 100.0) if len(tail) > 0 else var_95

    total_fees = float(sim_df["fee"].sum())
    turnover_ann = float(sim_df["turnover"].sum() * (252.0 / max(n_days, 1)) * 100.0)
    n_trades = int((sim_df["turnover"] > 1e-4).sum())
    avg_expo = float(sim_df["weight"].mean() * 100.0)

    return {
        "Strategie": name,
        "Capital_Final_$": round(final_cap, 2),
        "Rendement_Total_%": round(total_ret, 2),
        "Rend_Ann_%": round(ann_ret, 2),
        "Vol_Ann_%": round(ann_vol, 2),
        "Sharpe": round(sharpe, 3),
        "Max_Drawdown_%": round(max_dd, 2),
        "Perte_Extreme_%": round(worst_day, 2),
        "VaR95_Portf_%": round(var_95, 2),
        "ES95_Portf_%": round(es_95, 2),
        "Exposition_Moy_%": round(avg_expo, 1),
        "Nb_Ordres": n_trades,
        "Frais_Totaux_$": round(total_fees, 2),
        "Turnover_Ann_%": round(turnover_ann, 1),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EXPERIENCE DISTINCTIVE B01 : REGIME CALME VS REGIME AGITE (SANS FUITE)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_volatility_regimes(df: pd.DataFrame, sim_fixed: pd.DataFrame, sim_garch: pd.DataFrame) -> pd.DataFrame:
    """
    Compare le sizing fixe vs le sizing dynamique GARCH dans deux regimes :
      - Regime Faible Volatilite (vol_20 <= mediane historique connue jusqu'a t)
      - Regime Forte Volatilite  (vol_20 >  mediane historique connue jusqu'a t)
    Zero lookahead : la mediane est calculee en fenetre expansive jusqu'a t.
    """
    vol_hist_median = df["vol_20"].expanding(min_periods=20).median().bfill()
    high_vol_mask = (df["vol_20"] > vol_hist_median).values
    low_vol_mask  = ~high_vol_mask

    rows = []
    for regime_label, mask in [("Faible Volatilite (Calme)", low_vol_mask), ("Forte Volatilite (Agite)", high_vol_mask)]:
        for strat_label, sim in [("Sizing Fixe (Sans GARCH)", sim_fixed), ("Sizing Dynamique (Avec GARCH)", sim_garch)]:
            sub_rets = sim["ret"].values[mask]
            n = len(sub_rets)
            if n == 0:
                continue
            ann_ret = float(((np.prod(1.0 + sub_rets)) ** (252.0 / max(n, 1)) - 1.0) * 100.0)
            ann_vol = float(np.std(sub_rets, ddof=1) * np.sqrt(252.0) * 100.0) if n > 1 else 0.0
            sharpe  = float((np.mean(sub_rets) / np.std(sub_rets, ddof=1)) * np.sqrt(252.0)) if np.std(sub_rets, ddof=1) > 1e-12 else 0.0
            worst   = float(np.min(sub_rets) * 100.0)
            expo    = float(sim["weight"].values[mask].mean() * 100.0)
            rows.append({
                "Regime": regime_label,
                "Strategie": strat_label,
                "Nb_Seances": int(n),
                "Exposition_Moy_%": round(expo, 1),
                "Rend_Ann_%": round(ann_ret, 2),
                "Vol_Ann_%": round(ann_vol, 2),
                "Sharpe": round(sharpe, 3),
                "Pire_Jour_%": round(worst, 2),
            })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. VISUALISATION D06 (4 PANNEAUX D'AUDIT)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_d06_results(df_test, sims_dict, regime_df):
    """Genere la figure consolidee a 4 panneaux pour le Livrable D06."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    fig.suptitle(
        "D06 — Backtesting & Strategie Quantitative (Test Gele 2025-2026 | Capital = 100 000 USD)\n"
        "Variante B01 · QQQ vs SPY | Frais 0.10% par cote",
        fontsize=13, fontweight="bold"
    )
    plt.style.use("seaborn-v0_8-darkgrid")

    colors = {
        "Buy_Hold_QQQ": "#7f7f7f",
        "Buy_Hold_SPY": "#ff7f0e",
        "Logistic_L2 + GARCH": "#1f77b4",
        "PyTorch_GRU + GARCH": "#2ca02c",
        "Random_Forest + GARCH": "#9467bd",
        "PyTorch_GRU (Sans GARCH)": "#d62728",
    }

    # ── Panneau 1 : Courbes de Capital ──
    ax = axes[0, 0]
    for label, sim in sims_dict.items():
        if label in colors:
            ls = "--" if "Buy_Hold" in label or "Sans GARCH" in label else "-"
            lw = 2.0 if "GARCH)" not in label and "Buy_Hold" not in label else 1.4
            ax.plot(sim.index, sim["equity"], label=label.replace("_", " "), color=colors[label], ls=ls, lw=lw)
    ax.axhline(INITIAL_CAPITAL, color="black", ls=":", lw=0.8)
    ax.set_title("1. Courbes de Capital Nettes de Frais (USD)")
    ax.set_ylabel("Valeur du Portefeuille ($)")
    ax.legend(fontsize=8, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # ── Panneau 2 : Courbes de Drawdown ──
    ax = axes[0, 1]
    for label in ["Buy_Hold_QQQ", "Logistic_L2 + GARCH", "PyTorch_GRU + GARCH", "PyTorch_GRU (Sans GARCH)"]:
        if label in sims_dict:
            eq = sims_dict[label]["equity"].values
            rm = np.maximum.accumulate(np.insert(eq, 0, INITIAL_CAPITAL))[1:]
            dd = (eq / rm - 1.0) * 100.0
            ax.plot(sims_dict[label].index, dd, label=label.replace("_", " "), color=colors[label], lw=1.4)
    ax.set_title("2. Drawdown Historique (%) — Controle des Pertes")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(fontsize=8, loc="lower left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # ── Panneau 3 : Exposition Dynamique w_t vs Volatilite GARCH ──
    ax = axes[1, 0]
    sim_gru = sims_dict["PyTorch_GRU + GARCH"]
    ax.fill_between(sim_gru.index, 0, sim_gru["weight"] * 100, color="#2ca02c", alpha=0.35, label="Exposition QQQ (%)")
    ax.set_ylabel("Exposition QQQ (%)", color="#2ca02c")
    ax.set_ylim(0, 110)

    ax2 = ax.twinx()
    ax2.plot(df_test.index, df_test["sigma_pred"] * 100, color="#d62728", lw=1.3, label="Volatilite GARCH σ_{t+1} (%)")
    ax2.set_ylabel("Volatilite GARCH (% / jour)", color="#d62728")
    ax.set_title("3. Pilotage Dynamique de l'Exposition par le Risque GARCH")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # ── Panneau 4 : Experience Distinctive B01 (Regime Calme vs Agite) ──
    ax = axes[1, 1]
    regimes = ["Faible Volatilite (Calme)", "Forte Volatilite (Agite)"]
    x = np.arange(len(regimes))
    w = 0.35
    sh_fixed = [regime_df[(regime_df["Regime"] == r) & (regime_df["Strategie"] == "Sizing Fixe (Sans GARCH)")]["Sharpe"].values[0] for r in regimes]
    sh_garch = [regime_df[(regime_df["Regime"] == r) & (regime_df["Strategie"] == "Sizing Dynamique (Avec GARCH)")]["Sharpe"].values[0] for r in regimes]
    ax.bar(x - w/2, sh_fixed, w, label="Sizing Fixe (Sans GARCH)", color="#d62728", alpha=0.8)
    ax.bar(x + w/2, sh_garch, w, label="Sizing Dynamique (Avec GARCH)", color="#2ca02c", alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=9)
    ax.set_ylabel("Ratio de Sharpe")
    ax.set_title("4. Experience Distinctive B01 : Sharpe par Regime de Volatilite")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "D06_backtest_comparatif.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PIPELINE D06 COMPLET
# ═══════════════════════════════════════════════════════════════════════════════

def run_d06_pipeline():
    print("=" * 72)
    print("  LIVRABLE D06 - STRATEGIE ET BACKTESTING (VARIANTE B01 : QQQ)")
    print("=" * 72)

    # 1. Chargement et fusion des donnees D02 + D04 + D05
    feat_df  = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    garch_df = pd.read_csv(GARCH_PATH, index_col=0, parse_dates=True)
    ml_df    = pd.read_csv(ML_PREDS_PATH, index_col=0, parse_dates=True)

    merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
    merged = merged.join(feat_df[["vol_20", "r_spy"]], how="inner")
    # Rendement SPY a t+1 pour le benchmark Buy-and-Hold SPY
    merged["r_spy_next"] = feat_df["r_spy"].shift(-1).reindex(merged.index).fillna(0.0)

    val_df  = merged[merged["split"] == "val"].copy()
    test_df = merged[merged["split"] == "test"].copy()

    print(f"[1/5] Donnees fusionnees : Validation = {len(val_df)} seances | Test Gele = {len(test_df)} seances")

    # 2. Calibration stricte sur Validation (2023-2024)
    print("\n[2/5] Calibration des seuils de strategie STRICTEMENT sur Validation...")
    candidates = ["Logistic_L2_Ridge", "PyTorch_GRU", "Random_Forest"]
    calibrated_params = {}
    for m in candidates:
        p = calibrate_strategy_on_validation(val_df, prob_col=f"prob_{m}", cost_per_side=COST_NOMINAL)
        calibrated_params[m] = p
        print(f"      {m:<20} -> theta_buy={p['theta_buy']}, sigma_target={p['sigma_target']*100:.2f}%, var_limit={p['var_limit']*100:.2f}%")

    # 3. Simulation sur Test Gele (2025-2026) — Couts Nominaux (0.10% par cote)
    print("\n[3/5] Simulation sur Test Gele (2025-2026) — Capital 100 000$ | Frais 0.10%/cote...")
    sims = {}
    metrics_list = []
    journals = []

    # Baselines passives : Buy & Hold QQQ, Buy & Hold SPY, 100% Cash
    w_bh = pd.DataFrame({"weight": np.ones(len(test_df)), "reason": "Buy & Hold passif"}, index=test_df.index)
    sim_qqq, _ = run_simulation(test_df, w_bh, cost_per_side=COST_NOMINAL, strategy_name="Buy_Hold_QQQ")
    sims["Buy_Hold_QQQ"] = sim_qqq
    metrics_list.append(compute_backtest_metrics(sim_qqq, "Buy & Hold QQQ"))

    spy_df = test_df.copy()
    spy_df["r_actual"] = test_df["r_spy_next"]
    sim_spy, _ = run_simulation(spy_df, w_bh, cost_per_side=COST_NOMINAL, strategy_name="Buy_Hold_SPY")
    sims["Buy_Hold_SPY"] = sim_spy
    metrics_list.append(compute_backtest_metrics(sim_spy, "Buy & Hold SPY (Benchmark)"))

    w_cash = pd.DataFrame({"weight": np.zeros(len(test_df)), "reason": "100% Cash"}, index=test_df.index)
    sim_cash, _ = run_simulation(test_df, w_cash, cost_per_side=COST_NOMINAL, strategy_name="Cash_100%")
    metrics_list.append(compute_backtest_metrics(sim_cash, "100% Cash (Sans Risque)"))

    # Strategies ML/DL : Sans GARCH vs Avec GARCH (D04)
    for m in candidates:
        p = calibrated_params[m]
        # Sans GARCH (sizing fixe 0% ou 100%)
        w_fix = generate_strategy_weights(test_df, f"prob_{m}", use_risk_filter=False, theta_buy=p["theta_buy"])
        sim_fix, _ = run_simulation(test_df, w_fix, cost_per_side=COST_NOMINAL, strategy_name=f"{m} (Sans GARCH)")
        sims[f"{m} (Sans GARCH)"] = sim_fix
        metrics_list.append(compute_backtest_metrics(sim_fix, f"{m} (Fixe Sans GARCH)"))

        # Avec GARCH + VaR (B01)
        w_dyn = generate_strategy_weights(
            test_df, f"prob_{m}", use_risk_filter=True,
            theta_buy=p["theta_buy"], sigma_target=p["sigma_target"], var_limit=p["var_limit"]
        )
        sim_dyn, j_dyn = run_simulation(test_df, w_dyn, cost_per_side=COST_NOMINAL, strategy_name=f"{m} + GARCH")
        sims[f"{m} + GARCH"] = sim_dyn
        metrics_list.append(compute_backtest_metrics(sim_dyn, f"{m} + GARCH (B01)"))
        journals.append(j_dyn)

    metrics_df = pd.DataFrame(metrics_list).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    print("\n" + "─" * 72)
    print("  RESULTATS BACKTEST — TEST GELE (2025-2026) | COUTS NOMINAUX (0.10%)")
    print("─" * 72)
    print(metrics_df.to_string(index=False))

    # 4. Sensibilite a couts doubles (0.20% par cote)
    print("\n[4/5] Test de sensibilite a COUTS DOUBLES (0.20% par cote = 0.40% aller-retour)...")
    sens_list = []
    for m in candidates:
        p = calibrated_params[m]
        w_dyn = generate_strategy_weights(
            test_df, f"prob_{m}", use_risk_filter=True,
            theta_buy=p["theta_buy"], sigma_target=p["sigma_target"], var_limit=p["var_limit"]
        )
        sim_2x, _ = run_simulation(test_df, w_dyn, cost_per_side=COST_DOUBLED, strategy_name=f"{m} + GARCH (2x Couts)")
        sens_list.append(compute_backtest_metrics(sim_2x, f"{m} + GARCH (2x Couts)"))
    sens_df = pd.DataFrame(sens_list)
    print(sens_df[["Strategie", "Capital_Final_$", "Rend_Ann_%", "Sharpe", "Max_Drawdown_%", "Frais_Totaux_$"]].to_string(index=False))

    # 5. Experience distinctive B01 : Regimes de volatilite (Calme vs Agite)
    print("\n[5/5] Experience distinctive B01 : Regime Calme vs Regime Agite (PyTorch_GRU)...")
    regime_df = evaluate_volatility_regimes(test_df, sims["PyTorch_GRU (Sans GARCH)"], sims["PyTorch_GRU + GARCH"])
    print(regime_df.to_string(index=False))

    # Exports
    full_journal = pd.concat(journals, ignore_index=True)
    full_journal.to_csv(JOURNAL_PATH, index=False)
    fig_path = plot_d06_results(test_df, sims, regime_df)

    print(f"\n[OK] Journal des trades exporte : {JOURNAL_PATH} ({len(full_journal)} ordres)")
    print(f"[OK] Graphique D06 genere       : {fig_path}")
    print("=" * 72)

    return {
        "metrics_df": metrics_df,
        "sens_df": sens_df,
        "regime_df": regime_df,
        "calibrated_params": calibrated_params,
        "fig_path": fig_path,
    }


if __name__ == "__main__":
    run_d06_pipeline()
