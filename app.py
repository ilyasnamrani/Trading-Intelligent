"""
D07 - Application Web Interactive Streamlit : QUANT LAB (Variante B01 · QQQ)
Projet : Trading Intelligent — De la donnee de marche a une application de trading quantitatif
Responsable pedagogique : Pr. Tawfik Masrour | FS Rabat

Lancement :
  streamlit run app.py

Les 6 espaces obligatoires :
  01 — Market Data
  02 — Model Laboratory
  03 — Risk Management
  04 — Trading Strategy
  05 — Backtesting
  06 — Paper Trading
"""

import os
import sys
import json
import importlib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_APP_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

_LOCAL_MODULES = (
    "data", "risk", "strategy", "backtest",
    "dl_models", "ml_models", "econometric",
    "models", "models.dl_models", "models.ml_models", "models.econometric",
    "live_data", "paper", "custom_data", "retraining", "ui_modes", "trading_desk",
)

# Evite le shadowing ou un cache perime lors d'un rechargement a chaud (Streamlit Cloud)
for _m_name in _LOCAL_MODULES:
    _m_obj = sys.modules.get(_m_name)
    if _m_obj is not None:
        _m_file = os.path.abspath(getattr(_m_obj, "__file__", "") or "")
        if _m_file and not _m_file.startswith(_SRC_DIR):
            sys.modules.pop(_m_name, None)

for _attempt in range(2):
    try:
        from data import ingest_and_audit, audit_quality, save_audit_record, clean_data, build_features, AUDIT_LOG_PATH
        from strategy import (
            generate_strategy_weights,
            generate_regression_strategy_weights,
            calibrate_strategy_on_validation,
        )
        from backtest import (
            run_simulation, compute_backtest_metrics, evaluate_volatility_regimes,
            INITIAL_CAPITAL, COST_NOMINAL, COST_DOUBLED
        )
        from paper import run_paper_trading_simulation, run_live_paper_trading, run_custom_paper_trading, run_paper_trading_from_frames
        from live_data import load_live_market_bundle
        from custom_data import load_uploaded_dataframe, detect_ohlcv_columns, run_custom_pipeline
        from retraining import (
            RETRAIN_PERIOD_OPTIONS,
            RETRAIN_STRATEGY_OPTIONS,
            DEFAULT_RETRAIN_PERIOD,
            check_retraining_needed,
            record_retraining_event,
            run_walk_forward_retraining,
        )
        from models.ml_models import build_ml_dataset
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
        from trading_desk import (
            DEFAULT_FEE_RATE,
            PORTFOLIO_PATH,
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
        break
    except ImportError:
        if _attempt == 1:
            raise
        for _m_name in _LOCAL_MODULES:
            sys.modules.pop(_m_name, None)
        importlib.invalidate_caches()

# ─── CONFIGURATION STREAMLIT ─────────────────────────────────────────────────
st.set_page_config(
    page_title="QUANT LAB | Trading Intelligent (B01 · QQQ)",
    layout="wide",
    initial_sidebar_state="expanded",
)

RAW_QQQ_PATH    = os.path.join("data", "raw", "QQQ_raw.csv")
RAW_SPY_PATH    = os.path.join("data", "raw", "SPY_raw.csv")
FEATURES_PATH   = os.path.join("data", "processed", "features.csv")
GARCH_PATH      = os.path.join("data", "processed", "garch_volatility.csv")
ML_PREDS_PATH   = os.path.join("data", "processed", "ml_predictions.csv")
ML_REG_PATH     = os.path.join("data", "processed", "ml_regression_predictions.csv")
CLS_METRICS_PATH = os.path.join("data", "processed", "d05_classification_metrics.csv")
REG_METRICS_PATH = os.path.join("data", "processed", "d05_regression_metrics.csv")


@st.cache_data
def load_all_data():
    feat = pd.read_csv(FEATURES_PATH, index_col=0, parse_dates=True)
    garch = pd.read_csv(GARCH_PATH, index_col=0, parse_dates=True)
    ml = pd.read_csv(ML_PREDS_PATH, index_col=0, parse_dates=True)
    ml_reg = pd.read_csv(ML_REG_PATH, index_col=0, parse_dates=True) if os.path.exists(ML_REG_PATH) else pd.DataFrame()
    cls_metrics = pd.read_csv(CLS_METRICS_PATH) if os.path.exists(CLS_METRICS_PATH) else pd.DataFrame()
    reg_metrics = pd.read_csv(REG_METRICS_PATH) if os.path.exists(REG_METRICS_PATH) else pd.DataFrame()
    qqq_raw = pd.read_csv(RAW_QQQ_PATH, index_col=0, parse_dates=True)
    spy_raw = pd.read_csv(RAW_SPY_PATH, index_col=0, parse_dates=True)
    return feat, garch, ml, ml_reg, cls_metrics, reg_metrics, qqq_raw, spy_raw


@st.cache_data(ttl=1800, show_spinner="Actualisation des données du marché LIVE (Yahoo Finance)...")
def get_live_market_data():
    feat, garch, ml, ml_reg, _, _, qqq_r, spy_r = load_all_data()
    return load_live_market_bundle(qqq_r, spy_r, feat, garch, ml, ml_reg, log_audit=False)


feat_df, garch_df, ml_df, ml_reg_df, cls_metrics_df, reg_metrics_df, qqq_raw, spy_raw = load_all_data()
live_bundle = None


# ─── BARRE LATERALE (3 MODES UTILISATEURS & LIVE PAR DEFAUT) ──────────────────
with st.sidebar:
    st.title("QUANT LAB")
    st.caption("Variante **B01 · QQQ (Nasdaq-100)** vs **SPY**")
    st.markdown("---")

    user_mode_label = st.radio("Mode d'utilisation", USER_MODES, index=1)
    mode_key = get_mode_key(user_mode_label)
    st.markdown("---")

    if mode_key == "expert":
        data_source = st.radio(
            "Source de données",
            ["Données Projet (QQQ / SPY)", "Mes Données Personnalisées (CSV / Excel)"],
        )
        is_custom_active = (data_source == "Mes Données Personnalisées (CSV / Excel)")
    else:
        is_custom_active = False
        if mode_key == "intermediaire":
            st.caption("Astuce : passez en **Mode Expert** pour déposer vos propres fichiers CSV/Excel.")

    if not is_custom_active:
        demo_mode = st.toggle(
            "Mode DEMO hors-ligne (snapshots gelés)",
            value=False,
            help="Désactivé par défaut : tous les profils utilisent les nouvelles données LIVE du marché.",
        )
        if not demo_mode:
            live_bundle = get_live_market_data()
            if live_bundle.get("live_ok"):
                st.success(
                    f"**LIVE actif** (jusqu'au {live_bundle['last_date']} | "
                    f"+{live_bundle['new_sessions_count']} séances)"
                )
            else:
                # Ne pas conserver un echec transitoire en cache pendant 30 min
                get_live_market_data.clear()
                st.warning(f"Live indisponible ({live_bundle.get('reason', 'hors-ligne')}). Repli sur snapshot gelé.")
            if st.button("Actualiser les données LIVE", use_container_width=True):
                get_live_market_data.clear()
                st.rerun()
        else:
            st.info("Mode DEMO hors-ligne actif (snapshots gelés)")
    else:
        demo_mode = True
        if st.session_state.get("custom_bundle") is not None:
            cb = st.session_state["custom_bundle"]
            st.success(f"Données actives : **{cb['asset_name']}** ({len(cb['feat_df'])} séances)")
        else:
            st.warning("Déposez vos données dans **01 — Market Data**.")

    st.markdown("---")
    if mode_key == "debutant":
        page = st.radio(
            "Menu Débutant",
            [
                "Conseil & Résultats (Simple)",
                "Trading Virtuel & Graphique",
                "Simuler mes 10 derniers jours",
                "Comprendre les termes",
            ],
        )
    else:
        page = st.radio(
            "Navigation des 6 Espaces",
            [
                "01 — Market Data",
                "02 — Model Laboratory",
                "03 — Risk Management",
                "04 — Trading Strategy",
                "05 — Backtesting",
                "06 — Paper Trading",
            ],
        )
    st.markdown("---")
    st.caption("Binôme : Namrani Ilyas & Atattou Youssef\nEncadrant : Pr. Tawfik Masrour")


custom_bundle = st.session_state.get("custom_bundle")

if is_custom_active and custom_bundle is not None:
    feat_df = custom_bundle["feat_df"]
    garch_df = custom_bundle["garch_df"]
    ml_df = custom_bundle["ml_df"]
    ml_reg_df = custom_bundle["ml_reg_df"]
    cls_metrics_df = pd.concat([
        custom_bundle["cls_val"].assign(split="val"),
        custom_bundle["cls_test"].assign(split="test"),
    ], ignore_index=True)
    reg_metrics_df = pd.concat([
        custom_bundle["reg_val"].assign(split="val"),
        custom_bundle["reg_test"].assign(split="test"),
    ], ignore_index=True)
    cls_champions = custom_bundle["cls_champions"]
    reg_champions = custom_bundle["reg_champions"]
    active_asset_label = custom_bundle["asset_name"]
    active_bench_label = custom_bundle["bench_name"]
else:
    if not demo_mode and live_bundle is not None and live_bundle.get("live_ok"):
        qqq_raw = live_bundle["qqq_raw"]
        spy_raw = live_bundle["spy_raw"]
        feat_df = live_bundle["feat_df"]
        garch_df = live_bundle["garch_df"]
        ml_df = live_bundle["ml_df"]
        if not live_bundle["ml_reg_df"].empty:
            ml_reg_df = live_bundle["ml_reg_df"]
    cls_champions = ["PyTorch_GRU", "Random_Forest", "Logistic_L2_Ridge"]
    reg_champions = ["PyTorch_LSTM_Reg", "Lasso_Regressor", "Decision_Tree_Reg"]
    active_asset_label = "QQQ"
    active_bench_label = "SPY"


def render_interactive_trading_desk(
    raw_price_df: pd.DataFrame,
    feat_src: pd.DataFrame,
    garch_src: pd.DataFrame,
    ml_src: pd.DataFrame,
    ml_reg_src: pd.DataFrame,
    asset_name: str,
    mode_key: str,
    default_capital: float = 10_000.0,
    cls_model: str = "PyTorch_GRU",
    reg_model: str = "PyTorch_LSTM_Reg",
    use_reg_ai: bool = False,
    theta_buy: float = 0.49,
    min_expected_ret: float = 0.0002,
    sigma_target: float = 0.02,
    var_limit: float = 0.045,
):
    """Interface de trading virtuel et graphique style TradingView partagee par les 3 niveaux."""
    price_df = raw_price_df.copy().sort_index()
    if "Close" not in price_df.columns and "close_qqq" in feat_src.columns:
        price_df["Close"] = feat_src["close_qqq"]

    if "virtual_portfolio" not in st.session_state:
        st.session_state["virtual_portfolio"] = load_portfolio(
            PORTFOLIO_PATH, default_capital=default_capital, asset_name=asset_name
        )
    pf = st.session_state["virtual_portfolio"]
    pf.setdefault("positions", {}).setdefault(asset_name, {"shares": 0.0, "avg_entry_price": 0.0})

    max_replay = min(60, max(0, len(price_df) - 25))
    if "replay_offset" not in st.session_state:
        st.session_state["replay_offset"] = 0
    st.session_state["replay_offset"] = min(st.session_state["replay_offset"], max_replay)

    # Barre de pilotage Replay / Seance Live
    rp_c1, rp_c2, rp_c3, rp_c4 = st.columns([2, 1, 1, 1])
    with rp_c1:
        replay_off = st.slider(
            "Position temporelle (0 = dernière séance Live ; > 0 = replay pas à pas)",
            0, max_replay, int(st.session_state["replay_offset"]),
            key="replay_slider_val",
        )
        st.session_state["replay_offset"] = replay_off
    with rp_c2:
        if st.button("Replay (-15 séances)", use_container_width=True, disabled=(max_replay < 15)):
            st.session_state["replay_offset"] = min(15, max_replay)
            st.rerun()
    with rp_c3:
        if st.button("Séance suivante (+1j)", use_container_width=True, disabled=(st.session_state["replay_offset"] <= 0)):
            st.session_state["replay_offset"] = max(0, st.session_state["replay_offset"] - 1)
            st.rerun()
    with rp_c4:
        if st.button("Revenir au Live", use_container_width=True, disabled=(st.session_state["replay_offset"] == 0)):
            st.session_state["replay_offset"] = 0
            st.rerun()

    end_pos = len(price_df) - st.session_state["replay_offset"]
    view_df = price_df.iloc[:end_pos].copy()
    exec_ts = view_df.index[-1]
    exec_date = exec_ts.strftime("%Y-%m-%d")
    exec_price = float(view_df["Close"].iloc[-1])
    prev_price = float(view_df["Close"].iloc[-2]) if len(view_df) >= 2 else exec_price
    day_pct = ((exec_price / prev_price) - 1.0) * 100.0 if prev_price > 0 else 0.0

    # Calcul du signal IA sur la seance affichee (<= exec_ts)
    ai_weight, ai_reason, ai_sig_lbl = 0.0, "Signal IA indisponible sur cette séance.", "CASH"
    try:
        g_sub = garch_src.loc[garch_src.index <= exec_ts, ["sigma_pred", "var_95", "es_95"]]
        if use_reg_ai and not ml_reg_src.empty and f"pred_ret_{reg_model}" in ml_reg_src.columns:
            m_sub = ml_reg_src.loc[ml_reg_src.index <= exec_ts].join(g_sub, how="inner")
            if not m_sub.empty:
                sig_df = generate_regression_strategy_weights(
                    m_sub.tail(5), pred_col=f"pred_ret_{reg_model}",
                    use_risk_filter=True, min_expected_ret=min_expected_ret,
                    sigma_target=sigma_target, var_limit=var_limit,
                )
                ai_weight = float(sig_df["weight"].iloc[-1])
                ai_reason = str(sig_df["reason"].iloc[-1])
                ai_sig_lbl = str(sig_df["signal_label"].iloc[-1])
        elif not ml_src.empty and f"prob_{cls_model}" in ml_src.columns:
            m_sub = ml_src.loc[ml_src.index <= exec_ts].join(g_sub, how="inner")
            if not m_sub.empty:
                sig_df = generate_strategy_weights(
                    m_sub.tail(5), prob_col=f"prob_{cls_model}",
                    use_risk_filter=True, theta_buy=theta_buy,
                    sigma_target=sigma_target, var_limit=var_limit,
                )
                ai_weight = float(sig_df["weight"].iloc[-1])
                ai_reason = str(sig_df["reason"].iloc[-1])
                ai_sig_lbl = str(sig_df["signal_label"].iloc[-1])
    except Exception:
        pass

    val = compute_portfolio_valuation(pf, asset_name, exec_price, current_date=exec_date)

    # Bandeau metriques du portefeuille virtuel
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Cours {asset_name} ({exec_date})", f"${exec_price:,.2f}", f"{day_pct:+.2f} %")
    k2.metric("Portefeuille Total", f"${val['total_equity']:,.2f}", f"{val['total_pnl']:+,.2f} $ ({val['total_pnl_pct']:+.2f} %)")
    k3.metric("Cash Disponible", f"${val['cash']:,.2f}", f"{(1.0 - val['current_weight'])*100:.1f} % liquide")
    pos_delta = f"Latent {val['unrealized_pnl']:+,.2f} $ ({val['unrealized_pnl_pct']:+.2f} %)" if val["shares"] > 0 else "Aucune position"
    k4.metric(f"Position {asset_name}", f"{val['shares']:.4f} parts (${val['position_value']:,.2f})", pos_delta)
    k5.metric("P&L Réalisé / Frais", f"${val['realized_pnl']:+,.2f}", f"Frais : ${val['total_fees']:,.2f}")

    # Barre d'outils du graphique TradingView
    ch_c1, ch_c2, ch_c3, ch_c4, ch_c5 = st.columns([2, 1, 1, 1, 1])
    horizon_map = {"1M (22j)": 22, "3M (63j)": 63, "6M (126j)": 126, "1A (252j)": 252, "2A (504j)": 504}
    horizon_lbl = ch_c1.selectbox("Horizon graphique", list(horizon_map.keys()), index=2, key=f"hz_{mode_key}")
    show_sma = ch_c2.checkbox("SMA 20/50", value=True, key=f"sma_{mode_key}")
    show_bb = ch_c3.checkbox("Bollinger", value=True, key=f"bb_{mode_key}")
    show_vol = ch_c4.checkbox("Volume", value=True, key=f"vol_{mode_key}")
    show_rsi = ch_c5.checkbox("RSI (14)", value=(mode_key != "debutant"), key=f"rsi_{mode_key}")

    chart_df = prepare_chart_dataframe(view_df, n_bars=horizon_map[horizon_lbl])
    chart_spec = build_trading_platform_chart(
        chart_df, trades=pf.get("trades", []), asset_name=asset_name,
        show_sma=show_sma, show_bb=show_bb, show_volume=show_vol, show_rsi=show_rsi,
    )
    st.altair_chart(chart_spec, use_container_width=True)
    if mode_key == "debutant":
        st.caption("Lecture graphique : vert = séance en hausse, rouge = séance en baisse, triangles = vos achats (vert) et ventes (rouge). Vous pouvez zoomer ou glisser sur le graphique.")
    else:
        st.caption("Graphique interactif (glisser/zoomer sur l'axe temporel) : chandeliers OHLC, SMA 20 (ambre), SMA 50 (bleu), Bollinger (20, 2σ), marqueurs ACHAT/VENTE, Volume & RSI(14).")

    # Zone passage d'ordres + Assistant IA & Courbe portefeuille
    col_ord, col_ai = st.columns([1.15, 1.0])

    with col_ord:
        st.subheader("Passer un Ordre sur votre Portefeuille Virtuel")
        ord_side = st.radio("Type d'opération", ["Acheter (BUY)", "Vendre (SELL)"], horizontal=True, key=f"side_{mode_key}")

        if "Acheter" in ord_side:
            max_buy = max_buyable_amount(val["cash"], DEFAULT_FEE_RATE)
            if max_buy < 1.0:
                st.warning("Cash insuffisant pour passer un achat. Vendez une part de votre position ou réinitialisez le portefeuille.")
            else:
                qb1, qb2, qb3 = st.columns(3)
                buy_key = f"buy_amt_{mode_key}"
                if buy_key not in st.session_state:
                    st.session_state[buy_key] = round(min(max_buy, max(100.0, max_buy * 0.25)), 2)
                if qb1.button("25 % du Cash", use_container_width=True, key=f"b25_{mode_key}"):
                    st.session_state[buy_key] = round(max_buy * 0.25, 2)
                if qb2.button("50 % du Cash", use_container_width=True, key=f"b50_{mode_key}"):
                    st.session_state[buy_key] = round(max_buy * 0.50, 2)
                if qb3.button("100 % du Cash", use_container_width=True, key=f"b100_{mode_key}"):
                    st.session_state[buy_key] = round(max_buy, 2)

                st.session_state[buy_key] = max(1.0, min(float(st.session_state[buy_key]), round(max_buy, 2)))
                amt_in = st.number_input(
                    f"Montant à investir en {asset_name} ($)",
                    min_value=1.0,
                    max_value=max(1.0, round(max_buy, 2)),
                    step=100.0,
                    key=buy_key,
                )
                est_shares = amt_in / exec_price
                est_fee = amt_in * DEFAULT_FEE_RATE
                st.caption(
                    f"Aperçu : ~{est_shares:.4f} parts à ${exec_price:,.2f} | "
                    f"Frais (0,10 %) : ${est_fee:,.2f} | "
                    f"Cash restant : ${max(0.0, val['cash'] - amt_in - est_fee):,.2f}"
                )
                if st.button("Confirmer l'ACHAT", type="primary", use_container_width=True, key=f"exec_buy_{mode_key}"):
                    try:
                        new_pf, tr = execute_order(
                            pf, side="BUY", asset_name=asset_name, price=exec_price,
                            trade_date=exec_date, amount_usd=amt_in,
                            note="Ordre manuel",
                        )
                        st.session_state["virtual_portfolio"] = new_pf
                        save_portfolio(new_pf, PORTFOLIO_PATH)
                        st.success(f"Achat exécuté : {tr['Quantite']} parts de {asset_name} à ${tr['Prix_$']:,.2f} (frais ${tr['Frais_$']:,.2f}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
        else:
            held = val["shares"]
            if held <= 1e-6:
                st.info(f"Vous ne détenez actuellement aucune part de {asset_name} à vendre.")
            else:
                qs1, qs2, qs3 = st.columns(3)
                sell_key = f"sell_qty_{mode_key}"
                if sell_key not in st.session_state:
                    st.session_state[sell_key] = round(held * 0.5, 4)
                if qs1.button("Vendre 25 %", use_container_width=True, key=f"s25_{mode_key}"):
                    st.session_state[sell_key] = round(held * 0.25, 4)
                if qs2.button("Vendre 50 %", use_container_width=True, key=f"s50_{mode_key}"):
                    st.session_state[sell_key] = round(held * 0.50, 4)
                if qs3.button("Tout vendre (100 %)", use_container_width=True, key=f"s100_{mode_key}"):
                    st.session_state[sell_key] = round(held, 4)

                st.session_state[sell_key] = max(0.0001, min(float(st.session_state[sell_key]), float(held)))
                qty_in = st.number_input(
                    f"Quantité de {asset_name} à vendre (max {held:.4f})",
                    min_value=0.0001,
                    max_value=float(held),
                    step=max(0.01, round(held / 10.0, 4)),
                    format="%.4f",
                    key=sell_key,
                )
                gross_s = qty_in * exec_price
                fee_s = gross_s * DEFAULT_FEE_RATE
                est_pnl = (exec_price - val["avg_entry_price"]) * qty_in - fee_s
                st.caption(
                    f"Produit net : ${gross_s - fee_s:,.2f} (frais ${fee_s:,.2f}) | "
                    f"Gain/Perte réalisé estimé : {est_pnl:+,.2f} $"
                )
                if st.button("Confirmer la VENTE", type="primary", use_container_width=True, key=f"exec_sell_{mode_key}"):
                    try:
                        new_pf, tr = execute_order(
                            pf, side="SELL", asset_name=asset_name, price=exec_price,
                            trade_date=exec_date, shares=qty_in,
                            note="Ordre manuel",
                        )
                        st.session_state["virtual_portfolio"] = new_pf
                        save_portfolio(new_pf, PORTFOLIO_PATH)
                        st.success(f"Vente exécutée : {tr['Quantite']} parts de {asset_name} à ${tr['Prix_$']:,.2f} (P&L {tr['PnL_Realise_$']:+,.2f} $).")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    with col_ai:
        st.subheader("Assistant IA & Évolution du Portefeuille")
        reb = compute_ai_rebalance_order(pf, asset_name, ai_weight, exec_price, DEFAULT_FEE_RATE)
        st.info(
            f"**Recommandation IA ({exec_date}) :** exposition cible **{ai_weight*100:.1f} %** (`{ai_sig_lbl}`).\n\n"
            f"{ai_reason}\n\n"
            f"**Ajustement proposé :** {reb['reason']}"
        )
        if reb["action"] in ("BUY", "SELL"):
            btn_lbl = (
                f"Appliquer le conseil IA : Acheter ${reb['amount_usd']:,.2f}"
                if reb["action"] == "BUY"
                else f"Appliquer le conseil IA : Vendre {reb['shares']:.4f} parts"
            )
            if st.button(btn_lbl, use_container_width=True, key=f"ai_apply_{mode_key}"):
                try:
                    new_pf, _ = execute_order(
                        pf,
                        side=reb["action"],
                        asset_name=asset_name,
                        price=exec_price,
                        trade_date=exec_date,
                        amount_usd=reb["amount_usd"] if reb["action"] == "BUY" else None,
                        shares=reb["shares"] if reb["action"] == "SELL" else None,
                        note=f"Rééquilibrage IA ({ai_sig_lbl})",
                    )
                    st.session_state["virtual_portfolio"] = new_pf
                    save_portfolio(new_pf, PORTFOLIO_PATH)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        eq_chart = build_portfolio_equity_chart(pf, val["total_equity"], exec_date)
        st.altair_chart(eq_chart, use_container_width=True)

    # Historique des ordres executes & Reinitialisation
    st.subheader("Carnet de vos Ordres Exécutés")
    trades_list = pf.get("trades", [])
    if trades_list:
        t_df = pd.DataFrame(trades_list).iloc[::-1].reset_index(drop=True)
        st.dataframe(t_df, use_container_width=True)
        t_csv = t_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Télécharger mon Historique de Trading (CSV)",
            data=t_csv,
            file_name="historique_trading_virtuel.csv",
            mime="text/csv",
            key=f"dl_tr_{mode_key}",
        )
    else:
        st.info("Aucun ordre passé pour le moment. Utilisez le panneau ci-dessus pour effectuer votre premier achat.")

    with st.expander("Réinitialiser ou modifier le capital initial du portefeuille virtuel"):
        rc1, rc2 = st.columns([2, 1])
        new_cap = rc1.number_input(
            "Nouveau capital de départ ($)",
            min_value=1000, max_value=1_000_000,
            value=int(default_capital), step=1000,
            key=f"reset_cap_{mode_key}",
        )
        if rc2.button("Réinitialiser le portefeuille", use_container_width=True, key=f"reset_btn_{mode_key}"):
            fresh = create_portfolio(initial_capital=float(new_cap), asset_name=asset_name)
            st.session_state["virtual_portfolio"] = fresh
            save_portfolio(fresh, PORTFOLIO_PATH)
            st.success(f"Portefeuille réinitialisé à ${new_cap:,.0f}.")
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# MODE 1 — DEBUTANT (SANS JARGON FINANCIER)
# ═══════════════════════════════════════════════════════════════════════════════
if mode_key == "debutant":
    st.title("Assistant d'Investissement Intelligent — Mode Découverte")
    st.caption(
        "Interface simplifiée sans jargon technique : vous choisissez votre budget et votre niveau de prudence, "
        "l'application s'occupe automatiquement des calculs complexes."
    )

    b_col1, b_col2, b_col3 = st.columns(3)
    user_capital = b_col1.number_input("Votre capital virtuel ($)", min_value=1000, max_value=500000, value=10000, step=1000)
    profile_name = b_col2.selectbox("Votre profil de prudence", list(RISK_PROFILES.keys()), index=1)
    ai_goal = b_col3.radio(
        "Méthode de l'IA",
        ["Prévoir la direction (hausse / baisse)", "Estimer le rendement attendu (%)"],
        horizontal=False,
    )
    prof = RISK_PROFILES[profile_name]
    st.info(f"**Profil choisi :** {prof['desc']}")
    scale = user_capital / INITIAL_CAPITAL

    if page == "Conseil & Résultats (Simple)":
        if "direction" in ai_goal:
            merged_b = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
            test_b = merged_b[merged_b["split"] == "test"].copy()
            w_dyn = generate_strategy_weights(
                test_b, prob_col="prob_PyTorch_GRU", use_risk_filter=True,
                theta_buy=prof["theta_buy"], sigma_target=prof["sigma_target"], var_limit=prof["var_limit"]
            )
            w_fix = generate_strategy_weights(
                test_b, prob_col="prob_PyTorch_GRU", use_risk_filter=False, theta_buy=prof["theta_buy"]
            )
        else:
            merged_b = ml_reg_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
            test_b = merged_b[merged_b["split"] == "test"].copy()
            w_dyn = generate_regression_strategy_weights(
                test_b, pred_col="pred_ret_PyTorch_LSTM_Reg", use_risk_filter=True,
                min_expected_ret=prof["min_expected_ret"], sigma_target=prof["sigma_target"], var_limit=prof["var_limit"]
            )
            w_fix = generate_regression_strategy_weights(
                test_b, pred_col="pred_ret_PyTorch_LSTM_Reg", use_risk_filter=False,
                min_expected_ret=prof["min_expected_ret"]
            )

        last_w = float(w_dyn["weight"].iloc[-1])
        last_lbl = str(w_dyn["signal_label"].iloc[-1])
        last_sig = float(test_b["sigma_pred"].iloc[-1])
        last_v95 = float(test_b["var_95"].iloc[-1])
        last_dt = test_b.index[-1].strftime("%d/%m/%Y")

        weather = describe_market_weather(last_sig, last_v95, prof["var_limit"])
        titre_ord, expl_ord = explain_decision_plain(last_w, last_sig, last_v95, prof["var_limit"], last_lbl)

        st.subheader(f"1. Que conseille l'application pour la séance suivant le {last_dt} ?")
        c_dec1, c_dec2 = st.columns(2)
        with c_dec1:
            st.success(f"### {titre_ord}\n\n{expl_ord}")
            st.metric("Somme à investir", f"${user_capital * last_w:,.0f}", f"Argent gardé à l'abri : ${user_capital * (1 - last_w):,.0f}")
        with c_dec2:
            st.warning(f"### Météo du marché : {weather['statut']}\n\n{weather['message']}")
            st.metric(
                "Perte max habituelle sur 1 jour (19 jours / 20)",
                f"-{last_v95 * 100:.2f} %",
                f"Soit environ -${user_capital * last_v95:,.0f} sur votre capital",
            )

        st.markdown("---")
        st.subheader("2. Combien auriez-vous gagné sur la période de test (2025–2026) ?")
        w_bh = pd.DataFrame({"weight": np.ones(len(test_b)), "reason": "Buy & Hold"}, index=test_b.index)
        sim_dyn, _ = run_simulation(test_b, w_dyn, initial_capital=user_capital, cost_per_side=COST_NOMINAL)
        sim_fix, _ = run_simulation(test_b, w_fix, initial_capital=user_capital, cost_per_side=COST_NOMINAL)
        sim_bh, _ = run_simulation(test_b, w_bh, initial_capital=user_capital, cost_per_side=COST_NOMINAL)

        m_dyn = compute_backtest_metrics(sim_dyn, "Avec bouclier automatique", initial_capital=user_capital)
        m_fix = compute_backtest_metrics(sim_fix, "Sans bouclier de risque", initial_capital=user_capital)
        m_bh = compute_backtest_metrics(sim_bh, "Laisser dormir sur le marché", initial_capital=user_capital)

        k1, k2, k3, k4 = st.columns(4)
        gain_dyn = m_dyn["Capital_Final_$"] - user_capital
        k1.metric("Votre capital final (avec bouclier)", f"${m_dyn['Capital_Final_$']:,.0f}", f"{gain_dyn:+,.0f} $ ({m_dyn['Rendement_Total_%']:+.1f} %)")
        k2.metric("Sans bouclier de risque", f"${m_fix['Capital_Final_$']:,.0f}", f"{m_fix['Rendement_Total_%']:+.1f} %")
        k3.metric("En laissant sur le marché", f"${m_bh['Capital_Final_$']:,.0f}", f"{m_bh['Rendement_Total_%']:+.1f} %")
        k4.metric("Pire baisse temporaire (avec bouclier)", f"{m_dyn['Max_Drawdown_%']:.1f} %", f"Marché seul : {m_bh['Max_Drawdown_%']:.1f} %")

        st.caption(f"**Appréciation équilibre Gain / Tranquillité :** {rate_sharpe_plain(m_dyn['Sharpe'])} (frais de passage d'ordre déjà déduits).")

        st.line_chart(pd.DataFrame({
            "Avec Bouclier Automatique ($)": sim_dyn["equity"],
            "Sans Bouclier ($)": sim_fix["equity"],
            "Laisser dormir sur le marché ($)": sim_bh["equity"],
        }))

        st.subheader("3. Résumé complet Profit & Risque en français simple")
        st.dataframe(build_beginner_comparison_table(m_dyn, m_fix, m_bh, user_capital), use_container_width=True)

    elif page == "Trading Virtuel & Graphique":
        st.subheader("Plateforme de Trading Virtuel — Acheter, Vendre & Suivre le Graphique")
        is_reg_b = "rendement" in ai_goal
        render_interactive_trading_desk(
            raw_price_df=qqq_raw,
            feat_src=feat_df,
            garch_src=garch_df,
            ml_src=ml_df,
            ml_reg_src=ml_reg_df,
            asset_name=active_asset_label,
            mode_key="debutant",
            default_capital=float(user_capital),
            cls_model="PyTorch_GRU",
            reg_model="PyTorch_LSTM_Reg",
            use_reg_ai=is_reg_b,
            theta_buy=prof["theta_buy"],
            min_expected_ret=prof["min_expected_ret"],
            sigma_target=prof["sigma_target"],
            var_limit=prof["var_limit"],
        )

    elif page == "Simuler mes 10 derniers jours":
        st.subheader("Simulation concrète sur les 10 dernières séances observées")
        is_reg_b = "rendement" in ai_goal
        pt_mod = "PyTorch_LSTM_Reg" if is_reg_b else "PyTorch_GRU"
        j_raw, s_raw = run_paper_trading_from_frames(
            feat_df=feat_df,
            garch_df=garch_df,
            preds_df=ml_reg_df if is_reg_b else ml_df,
            model_name=pt_mod,
            is_regression=is_reg_b,
            n_sessions=10,
            use_risk_filter=True,
            theta_buy=prof["theta_buy"],
            min_expected_ret=prof["min_expected_ret"],
            sigma_target=prof["sigma_target"],
            var_limit=prof["var_limit"],
            export_csv=False,
        )
        j_simple = simplify_paper_journal(j_raw, scale_factor=scale)
        cap_fin = s_raw["capital_final"] * scale
        pnl_fin = s_raw["pnl_total"] * scale

        c1, c2, c3 = st.columns(3)
        c1.metric("Capital de départ", f"${user_capital:,.0f}")
        c2.metric("Capital après 10 séances", f"${cap_fin:,.2f}", f"{pnl_fin:+,.2f} $")
        c3.metric("Performance sur la période", f"{s_raw['rendement_%']:+.2f} %")
        st.dataframe(j_simple, use_container_width=True)

    else:
        st.subheader("Comprendre le vocabulaire du projet en français simple")
        st.write("Voici la traduction des termes financiers utilisés dans les modes Intermédiaire et Expert :")
        st.table(pd.DataFrame(BEGINNER_GLOSSARY))

    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# 01 — MARKET DATA (MODES INTERMEDIAIRE & EXPERT)
# ═══════════════════════════════════════════════════════════════════════════════
if page == "01 — Market Data":
    st.header("01 — Market Data : Ingestion, Qualité & Provenance")

    if is_custom_active:
        st.info(
            "**Format accepté :** un simple fichier CSV/Excel avec au minimum **une colonne Date et une colonne Prix de clôture (`Close`)** suffit "
            "(l'application calcule automatiquement les rendements, `vol_20`, `RSI`, `SMA`, `MACD` et `GARCH(1,1)`). "
            "Vous pouvez aussi inclure `Open, High, Low, Volume`, un benchmark optionnel et vos propres colonnes numériques."
        )
        sample_csv = "Date,Close,Open,High,Low,Volume\n2024-01-02,100.5,100.0,101.2,99.8,1250000\n2024-01-03,101.2,100.6,101.8,100.3,1180000\n"
        st.download_button(
            "Télécharger un gabarit CSV exemple",
            data=sample_csv.encode("utf-8"),
            file_name="modele_donnees_personnalisees.csv",
            mime="text/csv",
        )

        up_col1, up_col2 = st.columns(2)
        uploaded_asset = up_col1.file_uploader("1. Fichier de votre actif cible (CSV ou Excel, min. 120 séances)", type=["csv", "xlsx", "xls"])
        bench_mode = up_col2.radio(
            "2. Benchmark (optionnel)",
            ["Aucun (mode univarié)", "Utiliser SPY du projet (si mêmes dates)", "Déposer un fichier benchmark (CSV/Excel)"],
        )
        uploaded_bench = None
        if bench_mode == "Déposer un fichier benchmark (CSV/Excel)":
            uploaded_bench = up_col2.file_uploader("Fichier benchmark (CSV ou Excel)", type=["csv", "xlsx", "xls"], key="bench_up")

        if uploaded_asset is not None:
            try:
                raw_up_df = load_uploaded_dataframe(uploaded_asset, uploaded_asset.name)
                st.write(f"Aperçu brut ({len(raw_up_df)} lignes × {raw_up_df.shape[1]} colonnes) :")
                st.dataframe(raw_up_df.head(5), use_container_width=True)

                detected = detect_ohlcv_columns(raw_up_df)
                cols_all = list(raw_up_df.columns)
                opt_choices = ["(Aucun)"] + cols_all

                mc1, mc2, mc3 = st.columns(3)
                asset_name_in = mc1.text_input("Nom de l'actif", value=os.path.splitext(uploaded_asset.name)[0][:15].upper())
                date_col = mc2.selectbox("Colonne Date *", cols_all, index=cols_all.index(detected["date"]) if detected["date"] in cols_all else 0)
                close_col = mc3.selectbox("Colonne Prix Clôture *", cols_all, index=cols_all.index(detected["close"]) if detected["close"] in cols_all else 0)

                oc1, oc2, oc3, oc4 = st.columns(4)
                open_col = oc1.selectbox("Open (opt.)", opt_choices, index=opt_choices.index(detected["open"]) if detected["open"] in opt_choices else 0)
                high_col = oc2.selectbox("High (opt.)", opt_choices, index=opt_choices.index(detected["high"]) if detected["high"] in opt_choices else 0)
                low_col  = oc3.selectbox("Low (opt.)", opt_choices, index=opt_choices.index(detected["low"]) if detected["low"] in opt_choices else 0)
                vol_col  = oc4.selectbox("Volume (opt.)", opt_choices, index=opt_choices.index(detected["volume"]) if detected["volume"] in opt_choices else 0)

                reserved = {date_col, close_col, open_col, high_col, low_col, vol_col}
                extra_candidates = [c for c in cols_all if c not in reserved]
                extra_cols = st.multiselect(
                    "Attributs explicatifs personnalisés supplémentaires (optionnel)",
                    extra_candidates,
                    help="Sélectionnez des colonnes numériques connues à la clôture t à ajouter aux modèles.",
                )

                sc1, sc2, sc3 = st.columns(3)
                train_pct = sc1.slider("% Entraînement (Train)", 45, 75, 60, 5)
                val_pct = sc2.slider("% Validation", 15, 30, 20, 5)
                include_dl_custom = sc3.checkbox("Inclure Deep Learning PyTorch (plus lent)", value=True)

                if st.button("Lancer Audit, GARCH & Modèles sur mes données", type="primary"):
                    mapping = {
                        "date": date_col,
                        "close": close_col,
                        "open": None if open_col == "(Aucun)" else open_col,
                        "high": None if high_col == "(Aucun)" else high_col,
                        "low": None if low_col == "(Aucun)" else low_col,
                        "volume": None if vol_col == "(Aucun)" else vol_col,
                    }
                    raw_b_df, b_map, b_name = None, None, "Aucun"
                    if bench_mode == "Utiliser SPY du projet (si mêmes dates)":
                        raw_b_df = spy_raw.reset_index()
                        b_map = {"date": raw_b_df.columns[0], "close": "Close"}
                        b_name = "SPY"
                    elif uploaded_bench is not None:
                        raw_b_df = load_uploaded_dataframe(uploaded_bench, uploaded_bench.name)
                        det_b = detect_ohlcv_columns(raw_b_df)
                        b_map = {"date": det_b["date"], "close": det_b["close"]}
                        b_name = os.path.splitext(uploaded_bench.name)[0][:15].upper()

                    with st.spinner("Audit qualité, GARCH(1,1) et entraînement Classification + Régression en cours..."):
                        bundle = run_custom_pipeline(
                            raw_up_df,
                            mapping=mapping,
                            raw_bench_df=raw_b_df,
                            bench_mapping=b_map,
                            extra_cols=extra_cols,
                            train_ratio=train_pct / 100.0,
                            val_ratio=val_pct / 100.0,
                            include_dl=include_dl_custom,
                            asset_name=asset_name_in or "CUSTOM",
                            bench_name=b_name,
                        )
                    st.session_state["custom_bundle"] = bundle
                    st.success(
                        f"Pipeline terminé sur **{bundle['asset_name']}** ! "
                        f"Splits : Train → {bundle['split_dates']['train_end']}, "
                        f"Val → {bundle['split_dates']['val_end']}, Test → {bundle['split_dates']['test_end']}. "
                        f"Explorez maintenant les espaces **02 à 06**."
                    )
                    st.rerun()
            except Exception as exc:
                st.error(f"Erreur lors du traitement du fichier : {exc}")

        if st.session_state.get("custom_bundle") is not None:
            cb = st.session_state["custom_bundle"]
            raw_c = cb["raw_asset"]
            feat_c = cb["feat_df"]
            st.markdown("---")
            st.subheader(f"Données actives : {cb['asset_name']} (Benchmark : {cb['bench_name']})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Séances valides", len(feat_c))
            m2.metric("Dernier prix", f"{raw_c['Close'].iloc[-1]:.2f}")
            m3.metric("Volatilité annualisée", f"{feat_c['r_qqq'].std() * np.sqrt(252) * 100:.2f} %")
            m4.metric("Variables utilisées", len(cb["feature_cols"]))

            t1, t2, t3 = st.tabs(["Prix & Volume", "Rendements Journaliers", "Rapport d'Audit Qualité"])
            with t1:
                st.line_chart(raw_c["Close"])
                if "Volume" in raw_c.columns:
                    st.bar_chart(raw_c["Volume"])
            with t2:
                st.line_chart(feat_c["r_qqq"] * 100)
            with t3:
                st.json(cb["audit_reports"])
    else:
        raw_disp_qqq = qqq_raw.copy()
        raw_disp_spy = spy_raw.copy()
        feat_disp    = feat_df.copy()

        if not demo_mode and live_bundle is not None and live_bundle.get("live_ok"):
            st.success(
                f"Mode Live actif : **{live_bundle['new_sessions_count']} nouvelle(s) séance(s) récente(s)** "
                f"intégrée(s) depuis Yahoo Finance (jusqu'au **{live_bundle['last_date']}**)."
            )

        st.markdown(
            f"**Source :** Yahoo Finance (`yfinance`, prix ajustés dividendes/splits) | "
            f"**Fréquence :** Journalière | **Période affichée :** {raw_disp_qqq.index.min().strftime('%Y-%m-%d')} → {raw_disp_qqq.index.max().strftime('%Y-%m-%d')}"
        )

        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            ticker = st.selectbox("Actif à explorer", ["QQQ (Actif principal B01)", "SPY (Benchmark S&P 500)"])
        with col2:
            min_d, max_d = feat_disp.index.min().date(), feat_disp.index.max().date()
            start_d = st.date_input("Date de début", value=min_d, min_value=min_d, max_value=max_d, key=f"start_d_{min_d}_{max_d}")
        with col3:
            end_d = st.date_input("Date de fin", value=max_d, min_value=min_d, max_value=max_d, key=f"end_d_{min_d}_{max_d}")

        if st.button("Exécuter Audit & Nettoyage Contrôlé (`audit_quality` + `clean_data`)"):
            with st.spinner("Audit qualité et nettoyage en cours..."):
                rep_q = audit_quality(raw_disp_qqq, "QQQ")
                rep_s = audit_quality(raw_disp_spy, "SPY")
                save_audit_record(
                    {"QQQ": rep_q, "SPY": rep_s},
                    source="streamlit_demo" if demo_mode else "streamlit_live"
                )
                st.success("Audit exécuté sur les données affichées et journalisé dans `data/processed/audit_history.json` !")
                st.json({"QQQ": rep_q, "SPY": rep_s})

        raw_sel = raw_disp_qqq if "QQQ" in ticker else raw_disp_spy
        sub = raw_sel.loc[str(start_d):str(end_d)]
        sub_feat = feat_disp.loc[str(start_d):str(end_d)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Séances affichées", len(sub))
        m2.metric("Dernier prix ajusté", f"${sub['Close'].iloc[-1]:.2f}")
        ret_col = "r_qqq" if "QQQ" in ticker else "r_spy"
        m3.metric("Volatilité annualisée", f"{sub_feat[ret_col].std() * np.sqrt(252) * 100:.2f} %")
        m4.metric("Valeurs manquantes", int(sub.isnull().sum().sum()))

        tab1, tab2, tab3 = st.tabs(["Prix & Volume", "Rendements Journaliers", "Journal d'Audit (D02)"])
        with tab1:
            st.subheader(f"Cours Ajusté — {ticker}")
            st.line_chart(sub["Close"])
            if "Volume" in sub.columns:
                st.subheader("Volume d'échanges")
                st.bar_chart(sub["Volume"])
        with tab2:
            st.subheader("Rendements Logarithmiques (%)")
            st.line_chart(sub_feat[ret_col] * 100)

            st.subheader(f"Comparatif Live Base 100 : QQQ vs SPY ({start_d} → {end_d})")
            sub_q = raw_disp_qqq.loc[str(start_d):str(end_d), "Close"]
            sub_s = raw_disp_spy.loc[str(start_d):str(end_d), "Close"]
            if not sub_q.empty and not sub_s.empty:
                base100_df = pd.DataFrame({
                    "QQQ (Base 100)": (sub_q / sub_q.iloc[0]) * 100.0,
                    "SPY (Base 100)": (sub_s / sub_s.iloc[0]) * 100.0,
                })
                st.line_chart(base100_df)

            if "vol_20" in sub_feat.columns:
                st.subheader("Volatilité Réalisée 20 jours annualisée (%)")
                st.line_chart(sub_feat["vol_20"] * np.sqrt(252) * 100.0)

            fig_path = os.path.join("reports", "figures", "D02_audit_donnees.png")
            if os.path.exists(fig_path):
                with st.expander("Archive livrable D02 (figure statique générée sur le snapshot gelé au 2026-10-30)"):
                    st.image(fig_path, caption="Audit visuel D02 (QQQ vs SPY — Snapshot gelé)", use_container_width=True)
        with tab3:
            if os.path.exists(AUDIT_LOG_PATH):
                with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
                    audit_hist = json.load(f)
                st.write(f"Nombre d'audits enregistrés : **{len(audit_hist)}**")
                st.json(audit_hist[-1])
            else:
                st.info("Aucun journal d'audit trouvé.")


if is_custom_active and custom_bundle is None and page != "01 — Market Data":
    st.warning("Aucun jeu de données personnalisé n'a encore été chargé. Rendez-vous dans **01 — Market Data** pour déposer votre fichier CSV/Excel et lancer l'entraînement.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# 02 — MODEL LABORATORY
# ═══════════════════════════════════════════════════════════════════════════════
if page == "02 — Model Laboratory":
    st.header(f"02 — Model Laboratory : {active_asset_label} (Classification & Régression)")

    tab_econ, tab_mldl, tab_reg, tab_wf, tab_preds = st.tabs([
        "Économétrie (ARIMA / SARIMAX — D03)",
        "ML & DL Classification (D05)",
        "ML & DL Non-Classifiants / Régression (D05)",
        "Ré-entraînement Périodique (Walk-Forward)",
        "Prévisions Datées & Inspection"
    ])

    with tab_econ:
        if is_custom_active:
            st.info(
                f"Les benchmarks ci-contre sont entraînés directement sur vos données **{active_asset_label}** "
                f"avec {len(custom_bundle['feature_cols'])} variables explicatives : `{', '.join(custom_bundle['feature_cols'])}`."
            )
        else:
            st.subheader("Modélisation de la moyenne conditionnelle (D03)")
            st.markdown(
                "- **Stationnarité :** Test ADF ($p < 0{,}001$) $\\rightarrow d = 0$.\n"
                "- **Sélection BIC :** `ARIMA(1,0,0)` retenu (`BIC = -6704.04`).\n"
                "- **Saisonnalité :** `SARIMA` rejeté ($s=5$ et $s=21$, ANOVA jour de la semaine $p = 0{,}214$).\n"
                "- **SARIMAX(1,0,0)×(0,0,0)₀ + `r_spy_lag1` :** Hit Ratio **52,78 %** (Validation) et **50,31 %** (Test), résidus bruit blanc (Ljung-Box $p = 0{,}483$)."
            )
            d03_fig = os.path.join("reports", "figures", "D03_econometrie_comparatif.png")
            if os.path.exists(d03_fig):
                st.image(d03_fig, caption="D03 — Évaluation Économétrique (référence sur snapshot gelé au 2026-10-30)", use_container_width=True)

    with tab_mldl:
        if mode_key == "intermediaire":
            st.info(
                "**Comment lire ce tableau ?** Chaque modèle essaie de deviner si demain sera positif ou négatif. "
                "**Hit Ratio / Accuracy** = % de bonnes réponses (50 % = hasard). **Macro F1** vérifie que le modèle ne prédit pas toujours la même chose."
            )
        st.subheader("Benchmark Classification : Modèles ML + Architectures PyTorch")
        if is_custom_active:
            st.success(f"**Top 3 Champions Classification (Validation) :** {', '.join(cls_champions)}")
        else:
            st.markdown(
                "Sélection des hyperparamètres strictement limitée à la **Validation (2023–2024)** :\n"
                "- **Champion Validation :** `Logistic_L2_Ridge` (52,87 % Hit Ratio, 45,14 % Macro F1)\n"
                "- **Meilleur Deep Learning PyTorch :** `PyTorch_GRU` (52,49 % Val, **1er sur le Test Gelé à 50,73 %**)\n"
                "- **Meilleur Ensemble Arborescent sur Test :** `Random_Forest` (50,52 % Test ; `garch_vol` 3ème feature)"
            )
        if not cls_metrics_df.empty:
            split_cls = st.radio("Tableau Classification", ["Validation", "Test Gelé"], horizontal=True)
            sk = "val" if "Validation" in split_cls else "test"
            st.dataframe(cls_metrics_df[cls_metrics_df["split"] == sk].drop(columns=["split"]), use_container_width=True)
        if not is_custom_active:
            d05_fig = os.path.join("reports", "figures", "D05_ml_dl_comparatif.png")
            if os.path.exists(d05_fig):
                st.image(d05_fig, caption="D05 — Benchmark Classification ML & Deep Learning PyTorch (référence sur snapshot gelé au 2026-10-30)", use_container_width=True)

    with tab_reg:
        if mode_key == "intermediaire":
            st.info(
                "**Comment lire ce tableau ?** Ici les modèles prédisent la **variation exacte en %** de demain. "
                "**RMSE / MAE** = marge d'erreur moyenne (plus c'est bas, mieux c'est). **Hit Ratio** = % de fois où le signe (+ ou -) était juste."
            )
        st.subheader("Benchmark Non-Classifiant : Prédiction du Rendement Continu $\\hat{r}_{t+1}$")
        st.markdown(
            "Contrairement à la classification binaire (Hausse/Baisse), ces modèles prédisent directement **l'amplitude du rendement logarithmique** du lendemain $r_{t+1}$.\n"
            "La sélection des hyperparamètres se fait strictement sur **Validation** en minimisant le **RMSE**."
        )
        if not reg_metrics_df.empty:
            val_reg_tbl = reg_metrics_df[reg_metrics_df["split"] == "val"].drop(columns=["split"])
            test_reg_tbl = reg_metrics_df[reg_metrics_df["split"] == "test"].drop(columns=["split"])
            non_base_val = val_reg_tbl[val_reg_tbl["Modele"] != "Baseline_Moyenne_Train"]
            if not non_base_val.empty:
                champ_reg = non_base_val.iloc[0]
                st.success(
                    f"**Champion Régression (Validation) :** `{champ_reg['Modele']}` — "
                    f"RMSE = {champ_reg['RMSE_%']:.4f} %, MAE = {champ_reg['MAE_%']:.4f} %, "
                    f"Hit Ratio = {champ_reg['Hit_Ratio_%']:.2f} %"
                )
            split_reg = st.radio("Tableau Régression", ["Validation", "Test Gelé"], horizontal=True)
            st.dataframe(val_reg_tbl if "Validation" in split_reg else test_reg_tbl, use_container_width=True)
        else:
            st.info("Exécutez `python src/models/ml_models.py` pour générer les métriques de régression D05.")
        if not is_custom_active:
            d05_reg_fig = os.path.join("reports", "figures", "D05_regression_comparatif.png")
            if os.path.exists(d05_reg_fig):
                st.image(d05_reg_fig, caption="D05 — Benchmark Non-Classifiant (référence sur snapshot gelé au 2026-10-30)", use_container_width=True)

    with tab_wf:
        st.subheader("Ré-entraînement Périodique sur Nouvelles Données (Walk-Forward)")
        st.info(
            "**Pourquoi ré-entraîner tous les 21 jours (Mensuel recommandé) ?**\n"
            "Un modèle figé finit par se dégrader lorsque le régime de marché change (*concept drift*). "
            "Ré-entraîner toutes les **21 séances (1 mois boursier)** offre le meilleur équilibre : assez fréquent pour capter "
            "les nouveaux régimes de volatilité (`GARCH` + `StandardScaler` + ML/DL), sans réagir au bruit d'une seule journée ni exploser le temps de calcul."
        )

        wf_c1, wf_c2, wf_c3, wf_c4 = st.columns(4)
        wf_period_lbl = wf_c1.selectbox("Période de ré-entraînement", list(RETRAIN_PERIOD_OPTIONS.keys()), index=1)
        wf_period = RETRAIN_PERIOD_OPTIONS[wf_period_lbl]
        wf_win_lbl = wf_c2.selectbox("Fenêtre d'apprentissage", ["Expansive (tout le passé)", "Glissante (3 ans / 756j)"])
        wf_win_mode = "expanding" if "Expansive" in wf_win_lbl else "sliding"
        wf_task = wf_c3.radio("Approche", ["Classifiant", "Non-Classifiant (Régression)"], horizontal=False)
        wf_is_reg = ("Non-Classifiant" in wf_task)
        wf_model = wf_c4.selectbox(
            "Champion à ré-entraîner",
            reg_champions if wf_is_reg else cls_champions,
            key="wf_model_sel",
        )
        wf_strat_lbl = st.selectbox(
            "Stratégie des couches (Deep Learning PyTorch)",
            list(RETRAIN_STRATEGY_OPTIONS.keys()),
            index=0,
            help="Hybride : gèle les couches GRU/LSTM et ré-entraîne uniquement la tête finale chaque cycle, puis relance un ré-entraînement complet tous les ~63 jours.",
        )
        wf_strat_mode = RETRAIN_STRATEGY_OPTIONS[wf_strat_lbl]

        if st.button("Lancer la simulation Walk-Forward (Modèle Figé vs Ré-entraîné)", type="primary"):
            try:
                with st.spinner(f"Ré-entraînement périodique tous les {wf_period} jours en cours..."):
                    if is_custom_active:
                        wf_feat_df = custom_bundle["feat_df"]
                        wf_feat_cols = custom_bundle["feature_cols"]
                        wf_eval_dates = custom_bundle["splits"]["idx_test"]
                    else:
                        wf_feat_df, wf_feat_cols = build_ml_dataset(df=feat_df, garch_df=garch_df)
                        wf_eval_dates = ml_df[(ml_df["split"] == "test") & (ml_df.index.isin(wf_feat_df.index))].index

                    wf_res = run_walk_forward_retraining(
                        feat_df=wf_feat_df,
                        feature_cols=wf_feat_cols,
                        eval_dates=wf_eval_dates,
                        model_name=wf_model,
                        is_regression=wf_is_reg,
                        period_days=wf_period,
                        window_mode=wf_win_mode,
                        retrain_strategy=wf_strat_mode,
                    )
                    st.session_state["wf_result"] = wf_res
                    record_retraining_event(
                        latest_data_date=wf_eval_dates[-1].strftime("%Y-%m-%d"),
                        current_n_sessions=len(wf_feat_df),
                        period_days=wf_period,
                        models_retrained=[wf_model, "GARCH(1,1)"],
                        source="walk_forward_simulation",
                    )
            except Exception as exc:
                st.error(f"Impossible de lancer le Walk-Forward sur ce découpage : {exc}")

        if st.session_state.get("wf_result") is not None:
            wfr = st.session_state["wf_result"]
            st.success(f"Simulation terminée en {wfr['elapsed_s']} s ({wfr['n_cycles']} cycles de ré-entraînement exécutés).")
            st.subheader("Comparatif : Modèle Figé vs Ré-entraînement Périodique")
            st.dataframe(wfr["metrics_table"], use_container_width=True)
            st.subheader("Évolution du Capital (100 000 $ initiaux)")
            st.line_chart(wfr["equity_df"])
            st.subheader("Journal des Cycles de Ré-entraînement")
            st.dataframe(wfr["cycles_df"], use_container_width=True)

    with tab_preds:
        st.subheader("Prévisions hors-échantillon datées")
        c_p1, c_p2 = st.columns(2)
        pred_kind = c_p1.selectbox("Type de prévisions", ["Classification (ml_predictions.csv)", "Régression (ml_regression_predictions.csv)"])
        split_choice = c_p2.selectbox("Fenêtre temporelle", ["val", "test"])
        if "Classification" in pred_kind:
            sub_ml = ml_df[ml_df["split"] == split_choice]
            st.dataframe(sub_ml.tail(30), use_container_width=True)
        elif not ml_reg_df.empty:
            sub_reg = ml_reg_df[ml_reg_df["split"] == split_choice]
            st.dataframe(sub_reg.tail(30), use_container_width=True)
        else:
            st.info("Fichier `ml_regression_predictions.csv` non disponible.")


# ═══════════════════════════════════════════════════════════════════════════════
# 03 — RISK MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "03 — Risk Management":
    st.header(f"03 — Risk Management ({active_asset_label}) : Volatilité GARCH(1,1), VaR & ES")
    if mode_key == "intermediaire":
        st.info(
            "**En clair :** **GARCH** estime la *météo* (agitation) de demain ; **VaR 95 %** indique la perte maximale dans 19 jours sur 20 ; "
            "**ES 95 %** mesure la perte moyenne si l'on tombe dans les 5 % pires jours de crise."
        )

    c1, c2, c3, c4 = st.columns(4)
    if is_custom_active:
        gm = custom_bundle["garch_meta"]
        ar = custom_bundle["arch_report"]
        nu_txt = f"ν = {gm['nu']:.2f} | BIC {gm['bic']:.1f}" if not gm.get("fallback") else "Mode repli"
        c1.metric("Distribution retenue", gm["dist"], nu_txt)
        c2.metric("Volatilité moyenne GARCH", f"{garch_df['sigma_pred'].mean()*100:.2f} % / j", f"≈ {garch_df['sigma_pred'].mean()*np.sqrt(252)*100:.1f} % / an")
        c3.metric("VaR 95% moyenne", f"{garch_df['var_95'].mean()*100:.2f} %", f"ES 95% = {garch_df['es_95'].mean()*100:.2f} %")
        c4.metric("Effet ARCH (Train)", "CONFIRMÉ" if ar.get("effet_arch") else "FAIBLE", f"p = {ar.get('lm_pvalue', 1.0):.4f}")
    else:
        c1.metric("Distribution retenue", "Student-t", "ν = 4.04 | BIC 4872.91")
        c2.metric("Volatilité moyenne GARCH", f"{garch_df['sigma_pred'].mean()*100:.2f} % / j", f"≈ {garch_df['sigma_pred'].mean()*np.sqrt(252)*100:.1f} % / an")
        c3.metric("VaR 95% moyenne", f"{garch_df['var_95'].mean()*100:.2f} %", f"ES 95% = {garch_df['es_95'].mean()*100:.2f} %")
        c4.metric("VaR 99% (Kupiec)", "VALIDÉE", "p = 0.751 (0.90% obs.)")

    st.subheader(f"Volatilité Conditionnelle Prévue vs Seuils de VaR (jusqu'au {garch_df.index.max().strftime('%Y-%m-%d')})")
    chart_df = pd.DataFrame({
        "Volatilité GARCH σ_{t+1} (%)": garch_df["sigma_pred"] * 100,
        "VaR 95% (%)": garch_df["var_95"] * 100,
        "VaR 99% (%)": garch_df["var_99"] * 100,
    }, index=garch_df.index)
    st.line_chart(chart_df)

    tunnel_join = feat_df[["r_qqq"]].join(garch_df[["var_95", "var_99"]], how="inner")
    if not tunnel_join.empty:
        st.subheader(f"Tunnel de Risque Live : Rendements réels vs -VaR 95% / -VaR 99% (jusqu'au {tunnel_join.index.max().strftime('%Y-%m-%d')})")
        tunnel_df = pd.DataFrame({
            "Rendement observé (%)": tunnel_join["r_qqq"] * 100.0,
            "Seuil -VaR 95% (%)": -tunnel_join["var_95"] * 100.0,
            "Seuil -VaR 99% (%)": -tunnel_join["var_99"] * 100.0,
        }, index=tunnel_join.index)
        st.line_chart(tunnel_df.tail(252))

    if not is_custom_active:
        d04_fig = os.path.join("reports", "figures", "D04_risk_analysis.png")
        if os.path.exists(d04_fig):
            with st.expander("Archive livrable D04 (figure statique générée sur le snapshot gelé au 2026-10-30)"):
                st.image(d04_fig, caption="D04 — Diagnostics ARCH / GARCH & Tunnel de VaR (Snapshot gelé)", use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 04 — TRADING STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "04 — Trading Strategy":
    st.header(f"04 — Trading Strategy ({active_asset_label}) : Règle Décisionnelle (Long / Cash)")
    if mode_key == "intermediaire":
        st.info(
            "**Comment fonctionne la règle ?** Si l'IA n'est pas assez confiante (sous le seuil), on garde l'argent en sécurité (Cash). "
            "Si le signal est bon mais que le risque de chute (**VaR 95 %**) dépasse la limite d'urgence, on reste aussi en Cash ; sinon on ajuste la part investie selon l'agitation du marché (**GARCH**)."
        )

    st.info(
        "**Règle écrite :** Après clôture $t$, si le signal prédictif est insuffisant "
        "($P(r_{t+1} > 0) \\le \\theta_{\\text{achat}}$ en classification, ou $\\hat{r}_{t+1} \\le r_{\\min}$ en régression), "
        "on reste en **Cash (0 %)**. Sinon, on vérifie le coupe-circuit **VaR 95 %** puis on applique le "
        "*Volatility Targeting* GARCH : $w_t = \\min(1{,}0,\\ \\sigma_{\\text{cible}} / \\hat{\\sigma}_{t+1})$."
    )

    REG_CHAMPIONS = reg_champions
    CLS_CHAMPIONS = cls_champions

    strat_mode = st.radio(
        "Approche prédictive D05",
        ["Classifiant (Probabilité P(r > 0))", "Non-Classifiant (Régression rendement r_hat)"],
        horizontal=True,
        disabled=ml_reg_df.empty,
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    use_garch    = col_b.checkbox("Activer Filtre GARCH + VaR (B01)", value=True)
    sigma_target = col_d.slider("Volatilité cible σ_cible (%)", 1.00, 2.50, 2.00, 0.05) / 100.0
    var_limit    = st.slider("Coupe-circuit VaR 95% (%)", 3.00, 7.00, 4.50, 0.25) / 100.0

    if "Classifiant" in strat_mode:
        model_choice = col_a.selectbox("Champion Classification D05", CLS_CHAMPIONS)
        theta_buy    = col_c.slider("Seuil d'achat θ_buy", 0.45, 0.60, 0.49, 0.01)
        merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        test_merged = merged[merged["split"] == "test"].copy()
        sig_df = generate_strategy_weights(
            test_merged, prob_col=f"prob_{model_choice}",
            use_risk_filter=use_garch, theta_buy=theta_buy,
            sigma_target=sigma_target, var_limit=var_limit
        )
    else:
        reg_models = [m for m in REG_CHAMPIONS if f"pred_ret_{m}" in ml_reg_df.columns]
        model_choice = col_a.selectbox("Champion Régression D05", reg_models)
        min_ret      = col_c.slider("Rendement minimal attendu (%)", -0.10, 0.25, 0.02, 0.01) / 100.0
        merged = ml_reg_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        test_merged = merged[merged["split"] == "test"].copy()
        sig_df = generate_regression_strategy_weights(
            test_merged, pred_col=f"pred_ret_{model_choice}",
            use_risk_filter=use_garch, min_expected_ret=min_ret,
            sigma_target=sigma_target, var_limit=var_limit
        )

    last_row = sig_df.iloc[-1]
    last_date = sig_df.index[-1].strftime("%Y-%m-%d")
    s1, s2, s3 = st.columns(3)
    s1.metric("Dernière séance datée", last_date)
    s2.metric("Signal & Exposition cible", f"{last_row['signal_label']} ({last_row['weight']*100:.1f} %)")
    s3.metric("Maintien en Cash", f"{(1 - last_row['weight'])*100:.1f} %")
    st.success(f"**Motif explicite :** {last_row['reason']}")

    st.subheader(
        f"Historique des Signaux & Exposition Cible sur Test "
        f"({test_merged.index.min().strftime('%Y-%m-%d')} → {test_merged.index.max().strftime('%Y-%m-%d')})"
    )
    st.area_chart(sig_df["weight"] * 100)
    st.dataframe(sig_df.tail(20), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 05 — BACKTESTING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "05 — Backtesting":
    st.header("05 — Backtesting : Simulation 100 000 $ & Expérience B01")

    bt_mode = st.radio(
        "Type de modèle prédictif",
        ["Classifiant (Probabilité)", "Non-Classifiant (Régression)"],
        horizontal=True,
        disabled=ml_reg_df.empty,
    )
    c1, c2, c3 = st.columns(3)
    cost_choice = c2.radio("Scénario de coûts", ["Nominal (0.10% / côté)", "Coûts doublés (0.20% / côté)"])
    cost_val = COST_NOMINAL if "Nominal" in cost_choice else COST_DOUBLED

    if "Classifiant" in bt_mode:
        bt_model = c1.selectbox("Champion Classification", cls_champions)
        theta_bt = c3.slider("Seuil θ_buy", 0.45, 0.55, 0.49, 0.01)
        merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        join_cols = ["vol_20"] + (["r_spy"] if "r_spy" in feat_df.columns else [])
        merged = merged.join(feat_df[join_cols], how="inner")
        if "r_spy" in feat_df.columns:
            merged["r_spy_next"] = feat_df["r_spy"].shift(-1).reindex(merged.index).fillna(0.0)
        test_df = merged[merged["split"] == "test"].copy()

        w_fix = generate_strategy_weights(test_df, f"prob_{bt_model}", use_risk_filter=False, theta_buy=theta_bt)
        w_dyn = generate_strategy_weights(test_df, f"prob_{bt_model}", use_risk_filter=True, theta_buy=theta_bt, sigma_target=0.02, var_limit=0.045)
    else:
        reg_models_bt = [m for m in reg_champions if f"pred_ret_{m}" in ml_reg_df.columns]
        bt_model = c1.selectbox("Champion Régression", reg_models_bt)
        min_ret_bt = c3.slider("Rendement minimal attendu (%)", -0.10, 0.25, 0.02, 0.01) / 100.0
        merged = ml_reg_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        join_cols = ["vol_20"] + (["r_spy"] if "r_spy" in feat_df.columns else [])
        merged = merged.join(feat_df[join_cols], how="inner")
        if "r_spy" in feat_df.columns:
            merged["r_spy_next"] = feat_df["r_spy"].shift(-1).reindex(merged.index).fillna(0.0)
        test_df = merged[merged["split"] == "test"].copy()

        w_fix = generate_regression_strategy_weights(test_df, f"pred_ret_{bt_model}", use_risk_filter=False, min_expected_ret=min_ret_bt)
        w_dyn = generate_regression_strategy_weights(test_df, f"pred_ret_{bt_model}", use_risk_filter=True, min_expected_ret=min_ret_bt, sigma_target=0.02, var_limit=0.045)

    w_bh = pd.DataFrame({"weight": np.ones(len(test_df)), "reason": "Buy & Hold"}, index=test_df.index)
    sim_qqq, _ = run_simulation(test_df, w_bh, cost_per_side=cost_val, strategy_name=f"Buy_Hold_{active_asset_label}")

    sim_fix, _ = run_simulation(test_df, w_fix, cost_per_side=cost_val, strategy_name=f"{bt_model} (Fixe)")
    sim_dyn, journal_dyn = run_simulation(test_df, w_dyn, cost_per_side=cost_val, strategy_name=f"{bt_model} + GARCH")

    eq_dict = {
        f"{bt_model} + GARCH (B01)": sim_dyn["equity"],
        f"{bt_model} (Sans GARCH)": sim_fix["equity"],
        f"Buy & Hold {active_asset_label}": sim_qqq["equity"],
    }
    metrics_rows = [
        compute_backtest_metrics(sim_dyn, f"{bt_model} + GARCH (B01)"),
        compute_backtest_metrics(sim_fix, f"{bt_model} (Fixe Sans GARCH)"),
        compute_backtest_metrics(sim_qqq, f"Buy & Hold {active_asset_label}"),
    ]
    if "r_spy_next" in test_df.columns:
        spy_df = test_df.copy()
        spy_df["r_actual"] = test_df["r_spy_next"]
        sim_spy, _ = run_simulation(spy_df, w_bh, cost_per_side=cost_val, strategy_name=f"Buy_Hold_{active_bench_label}")
        eq_dict[f"Buy & Hold {active_bench_label}"] = sim_spy["equity"]
        metrics_rows.append(compute_backtest_metrics(sim_spy, f"Buy & Hold {active_bench_label}"))

    eq_df = pd.DataFrame(eq_dict)
    st.subheader("Courbe de Capital Net de Frais (Initial = 100 000 $)")
    st.line_chart(eq_df)

    metrics_tbl = pd.DataFrame(metrics_rows)
    st.subheader("Statistiques Nettes Comparatives")
    if mode_key == "intermediaire":
        st.caption(
            "**Sharpe** = gain obtenu par unité de risque pris (> 1 = bon) | "
            "**Max Drawdown** = pire chute du portefeuille entre un sommet et un creux | "
            "**VaR95 / ES95** = pertes extrêmes quotidiennes."
        )
    st.dataframe(metrics_tbl, use_container_width=True)

    st.subheader("Expérience Distinctive B01 : Régime Calme vs Régime Agité")
    reg_df = evaluate_volatility_regimes(test_df, sim_fix, sim_dyn)
    st.dataframe(reg_df, use_container_width=True)

    csv_bytes = journal_dyn.to_csv(index=False).encode("utf-8")
    st.download_button("Télécharger le Journal des Trades (CSV)", data=csv_bytes,
                       file_name=f"trade_journal_{bt_model}.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 06 — PAPER TRADING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "06 — Paper Trading":
    st.header(f"06 — Paper Trading ({active_asset_label}) : Plateforme & Simulation")
    tab_pt_live, tab_pt_auto = st.tabs([
        "Plateforme de Trading Virtuel (Ordres & Graphique Pro)",
        "Simulation Automatique IA & Registre (model_registry.json)",
    ])

    with tab_pt_live:
        td_raw_df = custom_bundle["raw_asset"] if (is_custom_active and custom_bundle is not None) else qqq_raw
        tc1, tc2, tc3 = st.columns(3)
        td_mode = tc1.radio(
            "Signal IA affiché",
            ["Classifiant", "Non-Classifiant (Régression)"],
            horizontal=True,
            disabled=ml_reg_df.empty,
            key="td_ai_mode",
        )
        td_is_reg = ("Non-Classifiant" in td_mode)
        td_model = tc2.selectbox(
            "Modèle de référence IA",
            reg_champions if td_is_reg else cls_champions,
            key="td_ai_model",
        )
        td_var_lim = tc3.slider("Coupe-circuit VaR 95% (%)", 3.0, 7.0, 4.5, 0.25, key="td_var_lim") / 100.0
        render_interactive_trading_desk(
            raw_price_df=td_raw_df,
            feat_src=feat_df,
            garch_src=garch_df,
            ml_src=ml_df,
            ml_reg_src=ml_reg_df,
            asset_name=active_asset_label,
            mode_key=mode_key,
            default_capital=100_000.0,
            cls_model=td_model if not td_is_reg else cls_champions[0],
            reg_model=td_model if td_is_reg else (reg_champions[0] if reg_champions else "PyTorch_LSTM_Reg"),
            use_reg_ai=td_is_reg,
            var_limit=td_var_lim,
        )

    with tab_pt_auto:
        if mode_key == "intermediaire":
            st.info(
                "**En clair :** Le Paper Trading simule jour après jour les ordres fictifs (Achat / Vente / Maintien) "
                "avec des frais réalistes de **0,10 %** par mouvement, sans aucun argent réel."
            )

        pt_mode = st.radio(
            "Approche prédictive (Paper Trading)",
            ["Classifiant (Probabilité)", "Non-Classifiant (Régression)"],
            horizontal=True,
            disabled=ml_reg_df.empty,
        )
        p1, p2, p3 = st.columns(3)
        is_reg_pt = ("Non-Classifiant" in pt_mode)
        if not is_reg_pt:
            pt_model = p1.selectbox("Champion Classification gelé", cls_champions)
        else:
            pt_model = p1.selectbox("Champion Régression gelé", reg_champions)
        n_sess   = p2.slider("Nombre de séances simulées (min. 5)", 5, 30, 10)
        pt_garch = p3.checkbox("Appliquer contrôle du risque GARCH + VaR", value=True)

        if is_custom_active:
            st.info(f"**Données personnalisées ({active_asset_label}) :** simulation sur les {n_sess} dernières séances de test.")
            journal_pt, summary_pt = run_custom_paper_trading(
                custom_bundle=custom_bundle,
                model_name=pt_model,
                is_regression=is_reg_pt,
                n_sessions=n_sess,
                use_risk_filter=pt_garch,
            )
        elif not demo_mode and live_bundle is not None and live_bundle.get("live_ok"):
            st.success(
                f"Mode Live actif : simulation sur les **{n_sess} dernières séances actuelles** "
                f"(jusqu'au **{live_bundle['last_date']}**) !"
            )
            journal_pt, summary_pt = run_paper_trading_from_frames(
                feat_df=feat_df,
                garch_df=garch_df,
                preds_df=ml_reg_df if is_reg_pt else ml_df,
                model_name=pt_model,
                is_regression=is_reg_pt,
                n_sessions=n_sess,
                use_risk_filter=pt_garch,
                export_csv=True,
            )
        else:
            st.info(
                "**Mode DEMO hors-ligne actif :** simulation reproductible sur les dernières séances observées "
                "du snapshot gelé (aucun argent réel, aucune clé API exposée)."
            )
            journal_pt, summary_pt = run_paper_trading_simulation(
                model_name=pt_model, n_sessions=n_sess, use_risk_filter=pt_garch, export_csv=True
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Séances documentées", summary_pt["nb_seances"])
        k2.metric("Capital Final Virtuel", f"${summary_pt['capital_final']:,.2f}", f"${summary_pt['pnl_total']:+,.2f}")
        k3.metric("Rendement Période", f"{summary_pt['rendement_%']:+.2f} %")
        k4.metric("Frais Simulés Totaux", f"${summary_pt['frais_totaux']:,.2f}")

        st.subheader("État du Portefeuille & Ordres Fictifs Datés")
        st.dataframe(journal_pt, use_container_width=True)

        pt_csv = journal_pt.to_csv(index=False).encode("utf-8")
        st.download_button("Exporter le Journal Paper Trading (CSV)", data=pt_csv,
                           file_name="paper_trading_journal.csv", mime="text/csv")

        st.markdown("---")
        st.subheader("Suivi du Ré-entraînement Périodique (`model_registry.json`)")
        if is_custom_active:
            st.info(
                f"**Jeu de données personnalisé ({active_asset_label}) :** entraîné sur {len(custom_bundle['splits']['idx_train'])} séances Train "
                f"(jusqu'au {custom_bundle['split_dates']['train_end']}). "
                f"Pour simuler un ré-entraînement périodique tous les {DEFAULT_RETRAIN_PERIOD} jours sur la fenêtre Test, "
                "utilisez l'onglet **Ré-entraînement Périodique (Walk-Forward)** dans **02 — Model Laboratory**."
            )
        else:
            reg_status = check_retraining_needed(
                latest_data_date=feat_df.index.max().strftime("%Y-%m-%d"),
                current_n_sessions=len(feat_df),
                period_days=DEFAULT_RETRAIN_PERIOD,
            )
            r1, r2, r3 = st.columns(3)
            r1.metric("Dernier entraînement enregistré", reg_status["last_trained_date"])
            r2.metric("Nouvelles séances accumulées", reg_status["new_sessions"], f"Seuil = {reg_status['period_days']} séances")
            r3.metric("Statut", "Ré-entraînement requis" if reg_status["needs_retrain"] else "À jour")
            if reg_status["needs_retrain"] and st.button("Ré-entraîner maintenant sur les nouvelles séances (Walk-Forward)"):
                with st.spinner("Ré-entraînement en cours sur l'historique actualisé..."):
                    wf_feat_df, wf_feat_cols = build_ml_dataset(df=feat_df, garch_df=garch_df)
                    wf_eval_dates = ml_df[(ml_df["split"] == "test") & (ml_df.index.isin(wf_feat_df.index))].index
                    wf_live_res = run_walk_forward_retraining(
                        feat_df=wf_feat_df,
                        feature_cols=wf_feat_cols,
                        eval_dates=wf_eval_dates,
                        model_name=pt_model,
                        is_regression=is_reg_pt,
                        period_days=DEFAULT_RETRAIN_PERIOD,
                        retrain_strategy="hybrid",
                    )
                    record_retraining_event(
                        latest_data_date=feat_df.index.max().strftime("%Y-%m-%d"),
                        current_n_sessions=len(feat_df),
                        period_days=DEFAULT_RETRAIN_PERIOD,
                        models_retrained=[pt_model, "GARCH(1,1)"],
                        source="paper_trading_auto_trigger",
                    )
                    st.session_state["wf_result"] = wf_live_res
                st.success("Modèles ré-entraînés et cycle enregistré dans `data/processed/model_registry.json` !")
                st.rerun()
