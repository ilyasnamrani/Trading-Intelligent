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
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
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
from paper import run_paper_trading_simulation, run_live_paper_trading

# ─── CONFIGURATION STREAMLIT ─────────────────────────────────────────────────
st.set_page_config(
    page_title="QUANT LAB | Trading Intelligent (B01 · QQQ)",
    page_icon="📈",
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


# ─── BARRE LATERALE (NAVIGATION & MODE DEMO) ─────────────────────────────────
with st.sidebar:
    st.title("📈 QUANT LAB")
    st.caption("Variante **B01 · QQQ (Nasdaq-100)** vs **SPY**")
    st.markdown("---")

    demo_mode = st.toggle("Mode DEMO hors-ligne (snapshots gelés)", value=True,
                          help="Utilise les donnees locales gelees pour garantir la demonstration sans reseau.")
    if demo_mode:
        st.success("Mode DEMO actif (100% hors-ligne)")
    else:
        st.info("Mode Live actif (Yahoo Finance)")

    st.markdown("---")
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


feat_df, garch_df, ml_df, ml_reg_df, cls_metrics_df, reg_metrics_df, qqq_raw, spy_raw = load_all_data()


# ═══════════════════════════════════════════════════════════════════════════════
# 01 — MARKET DATA
# ═══════════════════════════════════════════════════════════════════════════════
if page == "01 — Market Data":
    st.header("01 — Market Data : Ingestion, Qualité & Provenance")

    raw_disp_qqq = qqq_raw.copy()
    raw_disp_spy = spy_raw.copy()
    feat_disp    = feat_df.copy()

    if not demo_mode:
        try:
            import yfinance as yf
            live_q = yf.download("QQQ", start="2026-10-31", auto_adjust=True, progress=False)
            live_s = yf.download("SPY", start="2026-10-31", auto_adjust=True, progress=False)
            if isinstance(live_q.columns, pd.MultiIndex):
                live_q.columns = live_q.columns.get_level_values(0)
            if isinstance(live_s.columns, pd.MultiIndex):
                live_s.columns = live_s.columns.get_level_values(0)
            if not live_q.empty and not live_s.empty:
                raw_disp_qqq = clean_data(pd.concat([qqq_raw, live_q]), "QQQ")
                raw_disp_spy = clean_data(pd.concat([spy_raw, live_s]), "SPY")
                # Calculer les rendements a jour en memoire sans ecraser le snapshot gele
                tmp_feat = pd.DataFrame(index=raw_disp_qqq.index)
                tmp_feat["close_qqq"] = raw_disp_qqq["Close"]
                tmp_feat["close_spy"] = raw_disp_spy["Close"].reindex(raw_disp_qqq.index, method="ffill")
                tmp_feat["r_qqq"] = np.log(tmp_feat["close_qqq"] / tmp_feat["close_qqq"].shift(1))
                tmp_feat["r_spy"] = np.log(tmp_feat["close_spy"] / tmp_feat["close_spy"].shift(1))
                feat_disp = tmp_feat.dropna()
                st.success(
                    f"Mode Live : **{len(live_q)} nouvelle(s) séance(s)** ajoutée(s) et nettoyée(s) "
                    f"(jusqu'au {raw_disp_qqq.index.max().strftime('%Y-%m-%d')})."
                )
        except Exception as e:
            st.warning(f"Mode Live indisponible ({e}). Affichage du snapshot gelé.")

    st.markdown(
        f"**Source :** Yahoo Finance (`yfinance`, prix ajustés dividendes/splits) | "
        f"**Fréquence :** Journalière | **Période affichée :** {raw_disp_qqq.index.min().strftime('%Y-%m-%d')} → {raw_disp_qqq.index.max().strftime('%Y-%m-%d')}"
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        ticker = st.selectbox("Actif à explorer", ["QQQ (Actif principal B01)", "SPY (Benchmark S&P 500)"])
    with col2:
        min_d, max_d = feat_disp.index.min().date(), feat_disp.index.max().date()
        start_d = st.date_input("Date de début", value=min_d, min_value=min_d, max_value=max_d)
    with col3:
        end_d = st.date_input("Date de fin", value=max_d, min_value=min_d, max_value=max_d)

    if st.button("🔄 Exécuter Audit & Nettoyage Contrôlé (`audit_quality` + `clean_data`)"):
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
        fig_path = os.path.join("reports", "figures", "D02_audit_donnees.png")
        if os.path.exists(fig_path):
            st.image(fig_path, caption="Audit visuel D02 (QQQ vs SPY)", use_container_width=True)
    with tab3:
        if os.path.exists(AUDIT_LOG_PATH):
            with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
                audit_hist = json.load(f)
            st.write(f"Nombre d'audits enregistrés : **{len(audit_hist)}**")
            st.json(audit_hist[-1])
        else:
            st.info("Aucun journal d'audit trouvé.")


# ═══════════════════════════════════════════════════════════════════════════════
# 02 — MODEL LABORATORY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "02 — Model Laboratory":
    st.header("02 — Model Laboratory : Économétrie (D03), ML (12) & PyTorch DL (4)")

    tab_econ, tab_mldl, tab_reg, tab_preds = st.tabs([
        "Économétrie (ARIMA / SARIMAX — D03)",
        "ML & DL Classification (D05)",
        "ML & DL Non-Classifiants / Régression (D05)",
        "Prévisions Datées & Inspection"
    ])

    with tab_econ:
        st.subheader("Modélisation de la moyenne conditionnelle (D03)")
        st.markdown(
            "- **Stationnarité :** Test ADF ($p < 0{,}001$) $\\rightarrow d = 0$.\n"
            "- **Sélection BIC :** `ARIMA(1,0,0)` retenu (`BIC = -6704.04`).\n"
            "- **Saisonnalité :** `SARIMA` rejeté ($s=5$ et $s=21$, ANOVA jour de la semaine $p = 0{,}214$).\n"
            "- **SARIMAX(1,0,0)×(0,0,0)₀ + `r_spy_lag1` :** Hit Ratio **52,78 %** (Validation) et **50,31 %** (Test), résidus bruit blanc (Ljung-Box $p = 0{,}483$)."
        )
        d03_fig = os.path.join("reports", "figures", "D03_econometrie_comparatif.png")
        if os.path.exists(d03_fig):
            st.image(d03_fig, caption="D03 — Évaluation Économétrique", use_container_width=True)

    with tab_mldl:
        st.subheader("Benchmark Classification : 12 Modèles ML + 4 Architectures PyTorch")
        st.markdown(
            "Sélection des hyperparamètres strictement limitée à la **Validation (2023–2024)** :\n"
            "- **Champion Validation :** `Logistic_L2_Ridge` (52,87 % Hit Ratio, 45,14 % Macro F1)\n"
            "- **Meilleur Deep Learning PyTorch :** `PyTorch_GRU` (52,49 % Val, **1er sur le Test Gelé à 50,73 %**)\n"
            "- **Meilleur Ensemble Arborescent sur Test :** `Random_Forest` (50,52 % Test ; `garch_vol` 3ème feature)"
        )
        if not cls_metrics_df.empty:
            split_cls = st.radio("Tableau Classification", ["Validation (2023–2024)", "Test Gelé (2025–2026)"], horizontal=True)
            sk = "val" if "Validation" in split_cls else "test"
            st.dataframe(cls_metrics_df[cls_metrics_df["split"] == sk].drop(columns=["split"]), use_container_width=True)
        d05_fig = os.path.join("reports", "figures", "D05_ml_dl_comparatif.png")
        if os.path.exists(d05_fig):
            st.image(d05_fig, caption="D05 — Benchmark Classification ML & Deep Learning PyTorch", use_container_width=True)

    with tab_reg:
        st.subheader("Benchmark Non-Classifiant : Prédiction du Rendement Continu $\\hat{r}_{t+1}$")
        st.markdown(
            "Contrairement à la classification binaire (Hausse/Baisse), ces modèles prédisent directement **l'amplitude du rendement logarithmique** du lendemain $r_{t+1}$.\n"
            "La sélection des hyperparamètres se fait strictement sur **Validation (2023–2024)** en minimisant le **RMSE**."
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
            split_reg = st.radio("Tableau Régression", ["Validation (2023–2024)", "Test Gelé (2025–2026)"], horizontal=True)
            st.dataframe(val_reg_tbl if "Validation" in split_reg else test_reg_tbl, use_container_width=True)
        else:
            st.info("Exécutez `python src/models/ml_models.py` pour générer les métriques de régression D05.")
        d05_reg_fig = os.path.join("reports", "figures", "D05_regression_comparatif.png")
        if os.path.exists(d05_reg_fig):
            st.image(d05_reg_fig, caption="D05 — Benchmark Non-Classifiant (Régression sur r_{t+1})", use_container_width=True)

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
    st.header("03 — Risk Management : Volatilité GARCH(1,1), VaR & Expected Shortfall")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distribution retenue", "Student-t", "ν = 4.04 | BIC 4872.91")
    c2.metric("Volatilité moyenne GARCH", f"{garch_df['sigma_pred'].mean()*100:.2f} % / j", "≈ 27.9 % / an")
    c3.metric("VaR 95% moyenne", f"{garch_df['var_95'].mean()*100:.2f} %", f"ES 95% = {garch_df['es_95'].mean()*100:.2f} %")
    c4.metric("VaR 99% (Kupiec)", "VALIDÉE", "p = 0.751 (0.90% obs.)")

    st.subheader("Volatilité Conditionnelle Prévue vs Seuils de VaR (95% & 99%)")
    chart_df = pd.DataFrame({
        "Volatilité GARCH σ_{t+1} (%)": garch_df["sigma_pred"] * 100,
        "VaR 95% (%)": garch_df["var_95"] * 100,
        "VaR 99% (%)": garch_df["var_99"] * 100,
    }, index=garch_df.index)
    st.line_chart(chart_df)

    d04_fig = os.path.join("reports", "figures", "D04_risk_analysis.png")
    if os.path.exists(d04_fig):
        st.image(d04_fig, caption="D04 — Diagnostics ARCH / GARCH, Tunnel de VaR & Distribution Student-t", use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 04 — TRADING STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "04 — Trading Strategy":
    st.header("04 — Trading Strategy : Règle Décisionnelle Explicite (Long / Cash)")

    st.info(
        "**Règle écrite :** Après clôture $t$, si $P(r_{t+1} > 0) \\le \\theta_{\\text{achat}}$, "
        "on reste en **Cash (0 %)**. Sinon, on vérifie le coupe-circuit **VaR 95 %** puis on applique le "
        "*Volatility Targeting* GARCH : $w_t = \\min(1{,}0,\\ \\sigma_{\\text{cible}} / \\hat{\\sigma}_{t+1})$."
    )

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
        model_choice = col_a.selectbox("Modèle D05", ["PyTorch_GRU", "Random_Forest", "Logistic_L2_Ridge"])
        theta_buy    = col_c.slider("Seuil d'achat θ_buy", 0.45, 0.60, 0.49, 0.01)
        merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        test_merged = merged[merged["split"] == "test"].copy()
        sig_df = generate_strategy_weights(
            test_merged, prob_col=f"prob_{model_choice}",
            use_risk_filter=use_garch, theta_buy=theta_buy,
            sigma_target=sigma_target, var_limit=var_limit
        )
    else:
        reg_models = [c.replace("pred_ret_", "") for c in ml_reg_df.columns if c.startswith("pred_ret_") and "Baseline" not in c]
        model_choice = col_a.selectbox("Modèle Régression D05", reg_models)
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

    st.subheader("Historique des Signaux & Exposition Cible sur Test (2025–2026)")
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
        bt_model = c1.selectbox("Modèle prédictif", ["Random_Forest", "PyTorch_GRU", "Logistic_L2_Ridge"])
        theta_bt = c3.slider("Seuil θ_buy", 0.45, 0.55, 0.49, 0.01)
        merged = ml_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        merged = merged.join(feat_df[["vol_20", "r_spy"]], how="inner")
        merged["r_spy_next"] = feat_df["r_spy"].shift(-1).reindex(merged.index).fillna(0.0)
        test_df = merged[merged["split"] == "test"].copy()

        w_fix = generate_strategy_weights(test_df, f"prob_{bt_model}", use_risk_filter=False, theta_buy=theta_bt)
        w_dyn = generate_strategy_weights(test_df, f"prob_{bt_model}", use_risk_filter=True, theta_buy=theta_bt, sigma_target=0.02, var_limit=0.045)
    else:
        reg_models_bt = [c.replace("pred_ret_", "") for c in ml_reg_df.columns if c.startswith("pred_ret_") and "Baseline" not in c]
        bt_model = c1.selectbox("Modèle Régression", reg_models_bt)
        min_ret_bt = c3.slider("Rendement minimal attendu (%)", -0.10, 0.25, 0.02, 0.01) / 100.0
        merged = ml_reg_df.join(garch_df[["sigma_pred", "var_95", "es_95"]], how="inner")
        merged = merged.join(feat_df[["vol_20", "r_spy"]], how="inner")
        merged["r_spy_next"] = feat_df["r_spy"].shift(-1).reindex(merged.index).fillna(0.0)
        test_df = merged[merged["split"] == "test"].copy()

        w_fix = generate_regression_strategy_weights(test_df, f"pred_ret_{bt_model}", use_risk_filter=False, min_expected_ret=min_ret_bt)
        w_dyn = generate_regression_strategy_weights(test_df, f"pred_ret_{bt_model}", use_risk_filter=True, min_expected_ret=min_ret_bt, sigma_target=0.02, var_limit=0.045)

    w_bh = pd.DataFrame({"weight": np.ones(len(test_df)), "reason": "Buy & Hold"}, index=test_df.index)
    sim_qqq, _ = run_simulation(test_df, w_bh, cost_per_side=cost_val, strategy_name="Buy_Hold_QQQ")

    spy_df = test_df.copy()
    spy_df["r_actual"] = test_df["r_spy_next"]
    sim_spy, _ = run_simulation(spy_df, w_bh, cost_per_side=cost_val, strategy_name="Buy_Hold_SPY")

    sim_fix, _ = run_simulation(test_df, w_fix, cost_per_side=cost_val, strategy_name=f"{bt_model} (Fixe)")
    sim_dyn, journal_dyn = run_simulation(test_df, w_dyn, cost_per_side=cost_val, strategy_name=f"{bt_model} + GARCH")

    eq_df = pd.DataFrame({
        f"{bt_model} + GARCH (B01)": sim_dyn["equity"],
        f"{bt_model} (Sans GARCH)": sim_fix["equity"],
        "Buy & Hold QQQ": sim_qqq["equity"],
        "Buy & Hold SPY": sim_spy["equity"],
    })
    st.subheader("Courbe de Capital Net de Frais (Initial = 100 000 $)")
    st.line_chart(eq_df)

    metrics_tbl = pd.DataFrame([
        compute_backtest_metrics(sim_dyn, f"{bt_model} + GARCH (B01)"),
        compute_backtest_metrics(sim_fix, f"{bt_model} (Fixe Sans GARCH)"),
        compute_backtest_metrics(sim_qqq, "Buy & Hold QQQ"),
        compute_backtest_metrics(sim_spy, "Buy & Hold SPY"),
    ])
    st.subheader("Statistiques Nettes Comparatives")
    st.dataframe(metrics_tbl, use_container_width=True)

    st.subheader("Expérience Distinctive B01 : Régime Calme vs Régime Agité")
    reg_df = evaluate_volatility_regimes(test_df, sim_fix, sim_dyn)
    st.dataframe(reg_df, use_container_width=True)

    csv_bytes = journal_dyn.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Télécharger le Journal des Trades (CSV)", data=csv_bytes,
                       file_name=f"trade_journal_{bt_model}.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 06 — PAPER TRADING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "06 — Paper Trading":
    st.header("06 — Paper Trading : Simulation sur Nouvelles Séances Réelles")

    p1, p2, p3 = st.columns(3)
    pt_model = p1.selectbox("Modèle gelé", ["PyTorch_GRU", "Random_Forest", "Logistic_L2_Ridge"])
    n_sess   = p2.slider("Nombre de séances simulées (min. 5)", 5, 30, 10)
    pt_garch = p3.checkbox("Appliquer contrôle du risque GARCH + VaR", value=True)

    if demo_mode:
        st.info(
            "**Mode DEMO hors-ligne actif :** simulation reproductible sur les dernières séances observées "
            "du snapshot gelé (aucun argent réel, aucune clé API exposée)."
        )
        journal_pt, summary_pt = run_paper_trading_simulation(
            model_name=pt_model, n_sessions=n_sess, use_risk_filter=pt_garch, export_csv=True
        )
    else:
        try:
            with st.spinner("Téléchargement des nouvelles séances Yahoo Finance, audit et inférence en cours..."):
                journal_pt, summary_pt = run_live_paper_trading(
                    model_name=pt_model, n_sessions=n_sess, use_risk_filter=pt_garch, export_csv=True
                )
            st.success(
                f"Mode Live actif : **{summary_pt['nb_seances']} nouvelles séances réelles** "
                f"simulées du {journal_pt['Date'].iloc[0]} au {journal_pt['Date'].iloc[-1]} !"
            )
        except Exception as e:
            st.warning(f"Mode Live indisponible ({e}). Basculement automatique sur le Mode DEMO gelé.")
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
    st.download_button("⬇️ Exporter le Journal Paper Trading (CSV)", data=pt_csv,
                       file_name="paper_trading_journal.csv", mime="text/csv")
