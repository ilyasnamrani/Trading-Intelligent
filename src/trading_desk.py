"""
Module de Plateforme de Trading Virtuel & Graphiques Interactifs (Style TradingView).
Permet a toutes les categories d'utilisateurs (Debutant, Intermediaire, Expert) de :
  - Gerer un portefeuille virtuel (Cash, Position, PRU, P&L latent et realise)
  - Executer des ordres d'ACHAT et de VENTE valides contre le portefeuille (frais 0.10%)
  - Suivre automatiquement ou manuellement le signal de l'IA (Classification / Regression)
  - Visualiser un graphique professionnel multi-panneaux (Chandeliers OHLC, SMA, Bollinger,
    marqueurs d'ordres Achat/Vente, Volume et RSI 14) via Altair.
"""

import copy
import json
import os
import numpy as np
import pandas as pd
import altair as alt

DEFAULT_FEE_RATE = 0.0010  # 0.10 % par transaction (coherent avec backtest.py & paper.py)
PORTFOLIO_PATH = os.path.join("data", "processed", "virtual_portfolio.json")


def create_portfolio(initial_capital: float = 10_000.0, asset_name: str = "QQQ") -> dict:
    """Initialise un nouveau portefeuille virtuel."""
    cap = max(100.0, float(initial_capital))
    return {
        "initial_capital": cap,
        "cash": cap,
        "positions": {
            asset_name: {"shares": 0.0, "avg_entry_price": 0.0},
        },
        "realized_pnl": 0.0,
        "total_fees": 0.0,
        "trades": [],
        "equity_history": [],
    }


def load_portfolio(
    path: str = PORTFOLIO_PATH,
    default_capital: float = 10_000.0,
    asset_name: str = "QQQ",
) -> dict:
    """Charge le portefeuille persistant depuis JSON ou en cree un nouveau."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "cash" in data and "positions" in data:
                data["positions"].setdefault(asset_name, {"shares": 0.0, "avg_entry_price": 0.0})
                return data
        except Exception:
            pass
    return create_portfolio(initial_capital=default_capital, asset_name=asset_name)


def save_portfolio(portfolio: dict, path: str = PORTFOLIO_PATH) -> str:
    """Sauvegarde le portefeuille virtuel sur disque au format JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(portfolio, f, indent=2, ensure_ascii=False)
    return path


def max_buyable_amount(cash: float, fee_rate: float = DEFAULT_FEE_RATE) -> float:
    """Montant brut maximal achetable compte tenu des frais de courtage."""
    if cash <= 0.0:
        return 0.0
    return max(0.0, float(cash) / (1.0 + float(fee_rate)) - 1e-6)


def compute_portfolio_valuation(
    portfolio: dict,
    asset_name: str,
    current_price: float,
    current_date: str = None,
) -> dict:
    """Calcule la valorisation instantanee du portefeuille au cours `current_price`."""
    pos = portfolio.get("positions", {}).get(asset_name, {"shares": 0.0, "avg_entry_price": 0.0})
    shares = float(pos.get("shares", 0.0))
    avg_px = float(pos.get("avg_entry_price", 0.0))
    cash = float(portfolio.get("cash", 0.0))
    init_cap = float(portfolio.get("initial_capital", 10_000.0))
    price = float(current_price)

    pos_val = shares * price
    total_equity = cash + pos_val
    weight = (pos_val / total_equity) if total_equity > 0 else 0.0
    unrealized_pnl = (price - avg_px) * shares if shares > 1e-8 and avg_px > 0 else 0.0
    cost_basis = avg_px * shares
    unrealized_pct = (unrealized_pnl / cost_basis * 100.0) if cost_basis > 1e-8 else 0.0
    realized_pnl = float(portfolio.get("realized_pnl", 0.0))
    total_pnl = total_equity - init_cap
    total_pnl_pct = (total_pnl / init_cap * 100.0) if init_cap > 0 else 0.0

    return {
        "date": current_date or "",
        "asset": asset_name,
        "price": price,
        "initial_capital": init_cap,
        "cash": cash,
        "shares": shares,
        "avg_entry_price": avg_px,
        "position_value": pos_val,
        "total_equity": total_equity,
        "current_weight": weight,
        "unrealized_pnl": unrealized_pnl,
        "unrealized_pnl_pct": unrealized_pct,
        "realized_pnl": realized_pnl,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "total_fees": float(portfolio.get("total_fees", 0.0)),
        "nb_trades": len(portfolio.get("trades", [])),
    }


def execute_order(
    portfolio: dict,
    side: str,
    asset_name: str,
    price: float,
    trade_date: str,
    amount_usd: float = None,
    shares: float = None,
    fee_rate: float = DEFAULT_FEE_RATE,
    note: str = "Ordre manuel",
) -> tuple:
    """
    Execute un ordre d'ACHAT ('BUY') ou de VENTE ('SELL') en validant strictement
    la disponibilite du cash ou des actions en portefeuille.
    Retourne (nouveau_portefeuille, detail_ordre).
    """
    side_u = side.strip().upper()
    if side_u not in ("BUY", "SELL"):
        raise ValueError(f"Sens d'ordre invalide : {side}")
    px = float(price)
    if px <= 0.0 or not np.isfinite(px):
        raise ValueError("Cours d'execution invalide.")

    pf = copy.deepcopy(portfolio)
    pf.setdefault("positions", {})
    pos = pf["positions"].setdefault(asset_name, {"shares": 0.0, "avg_entry_price": 0.0})
    held_shares = float(pos["shares"])
    old_avg = float(pos["avg_entry_price"])
    cash = float(pf["cash"])

    if side_u == "BUY":
        if amount_usd is not None:
            gross_usd = float(amount_usd)
            qty = gross_usd / px
        elif shares is not None:
            qty = float(shares)
            gross_usd = qty * px
        else:
            raise ValueError("Precisez un montant ($) ou une quantite a acheter.")

        if gross_usd <= 0.0 or qty <= 0.0:
            raise ValueError("Le montant d'achat doit etre strictement positif.")

        fee = gross_usd * float(fee_rate)
        total_cost = gross_usd + fee
        if total_cost > cash + 1e-4:
            raise ValueError(
                f"Liquidites insuffisantes : cout total ${total_cost:,.2f} "
                f"(dont ${fee:,.2f} de frais) > Cash disponible ${cash:,.2f}."
            )

        new_cash = max(0.0, cash - total_cost)
        new_shares = held_shares + qty
        new_avg = ((held_shares * old_avg) + gross_usd) / new_shares if new_shares > 0 else 0.0
        pf["cash"] = new_cash
        pos["shares"] = new_shares
        pos["avg_entry_price"] = new_avg
        pf["total_fees"] = float(pf.get("total_fees", 0.0)) + fee
        realized_trade_pnl = 0.0
        ordre_lbl = "ACHAT"
    else:
        if held_shares <= 1e-8:
            raise ValueError(f"Aucune position detenue sur {asset_name} a vendre.")
        if shares is not None:
            qty = float(shares)
        elif amount_usd is not None:
            qty = float(amount_usd) / px
        else:
            raise ValueError("Precisez une quantite ou un montant ($) a vendre.")

        if qty <= 0.0:
            raise ValueError("La quantite a vendre doit etre strictement positive.")
        if qty > held_shares + 1e-6:
            raise ValueError(
                f"Position insuffisante : vous tentez de vendre {qty:.4f} parts "
                f"alors que vous en detenez {held_shares:.4f}."
            )
        qty = min(qty, held_shares)
        gross_usd = qty * px
        fee = gross_usd * float(fee_rate)
        net_proceeds = max(0.0, gross_usd - fee)
        realized_trade_pnl = (px - old_avg) * qty - fee

        rem_shares = held_shares - qty
        pf["cash"] = cash + net_proceeds
        if rem_shares <= 1e-8:
            pos["shares"] = 0.0
            pos["avg_entry_price"] = 0.0
        else:
            pos["shares"] = rem_shares
        pf["realized_pnl"] = float(pf.get("realized_pnl", 0.0)) + realized_trade_pnl
        pf["total_fees"] = float(pf.get("total_fees", 0.0)) + fee
        ordre_lbl = "VENTE"

    val_after = compute_portfolio_valuation(pf, asset_name, px, current_date=str(trade_date))
    trade_rec = {
        "Date": str(trade_date),
        "Actif": asset_name,
        "Ordre": ordre_lbl,
        "Quantite": round(qty, 4),
        "Prix_$": round(px, 2),
        "Montant_Brut_$": round(gross_usd, 2),
        "Frais_$": round(fee, 2),
        "PnL_Realise_$": round(realized_trade_pnl, 2),
        "Cash_Apres_$": round(val_after["cash"], 2),
        "Total_Portefeuille_$": round(val_after["total_equity"], 2),
        "Motif": note,
    }
    pf.setdefault("trades", []).append(trade_rec)
    pf.setdefault("equity_history", []).append({
        "Date": str(trade_date),
        "Step": len(pf.get("equity_history", [])) + 1,
        "Total_Portefeuille_$": round(val_after["total_equity"], 2),
        "Cash_$": round(val_after["cash"], 2),
        "Position_$": round(val_after["position_value"], 2),
        "Cours_$": round(px, 2),
    })
    return pf, trade_rec


def compute_ai_rebalance_order(
    portfolio: dict,
    asset_name: str,
    target_weight: float,
    current_price: float,
    fee_rate: float = DEFAULT_FEE_RATE,
) -> dict:
    """Calcule l'ordre d'achat ou de vente necessaire pour aligner le portefeuille sur la cible IA."""
    val = compute_portfolio_valuation(portfolio, asset_name, current_price)
    total_eq = val["total_equity"]
    target_val = total_eq * float(np.clip(target_weight, 0.0, 1.0))
    diff_usd = target_val - val["position_value"]
    min_thresh = max(25.0, 0.01 * total_eq)

    if diff_usd > min_thresh and val["cash"] > 10.0:
        buy_usd = min(diff_usd, max_buyable_amount(val["cash"], fee_rate))
        if buy_usd >= 10.0:
            return {
                "action": "BUY",
                "amount_usd": round(buy_usd, 2),
                "shares": round(buy_usd / current_price, 4),
                "reason": (
                    f"Exposition actuelle {val['current_weight']*100:.1f} % < "
                    f"cible IA {target_weight*100:.1f} % : acheter ~${buy_usd:,.2f}."
                ),
            }
    elif diff_usd < -min_thresh and val["shares"] > 1e-6:
        sell_shares = min(abs(diff_usd) / current_price, val["shares"])
        if sell_shares * current_price >= 10.0:
            return {
                "action": "SELL",
                "amount_usd": round(sell_shares * current_price, 2),
                "shares": round(sell_shares, 4),
                "reason": (
                    f"Exposition actuelle {val['current_weight']*100:.1f} % > "
                    f"cible IA {target_weight*100:.1f} % : vendre {sell_shares:.4f} parts."
                ),
            }

    return {
        "action": "HOLD",
        "amount_usd": 0.0,
        "shares": 0.0,
        "reason": f"Portefeuille deja aligne sur la cible IA ({target_weight*100:.1f} %).",
    }


def _compute_rsi_series(close_s: pd.Series, period: int = 14) -> pd.Series:
    delta = close_s.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def prepare_chart_dataframe(raw_df: pd.DataFrame, n_bars: int = 120) -> pd.DataFrame:
    """
    Prepare un DataFrame OHLCV + SMA20 + SMA50 + Bandes de Bollinger + RSI14
    pour le graphique type plateforme de trading.
    """
    df = raw_df.copy().sort_index()
    if "Close" not in df.columns and "close_qqq" in df.columns:
        df["Close"] = df["close_qqq"]

    has_ohlc = all(c in df.columns for c in ("Open", "High", "Low", "Close"))
    if not has_ohlc:
        df["Open"] = df["Close"].shift(1).fillna(df["Close"])
        df["High"] = df[["Open", "Close"]].max(axis=1)
        df["Low"] = df[["Open", "Close"]].min(axis=1)

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["SMA20"] + 2.0 * std20
    df["BB_Lower"] = df["SMA20"] - 2.0 * std20
    df["RSI14"] = _compute_rsi_series(df["Close"], 14)
    df["Direction"] = np.where(df["Close"] >= df["Open"], "Hausse", "Baisse")
    df["HasOHLC"] = bool(has_ohlc)

    sub = df.iloc[-max(20, int(n_bars)):].copy()
    sub["DateStr"] = sub.index.strftime("%Y-%m-%d")
    return sub


def build_trading_platform_chart(
    chart_df: pd.DataFrame,
    trades: list = None,
    asset_name: str = "QQQ",
    show_sma: bool = True,
    show_bb: bool = True,
    show_volume: bool = True,
    show_rsi: bool = True,
):
    """
    Construit un graphique interactif Altair multi-panneaux facon plateforme de trading :
      - Chandeliers japonais OHLC (vert/rouge) ou courbe si Close-only
      - Moyennes mobiles SMA 20 & SMA 50 + Bandes de Bollinger
      - Marqueurs d'ordres virtuels ACHAT (triangle vert) / VENTE (triangle rouge)
      - Histogramme des volumes + Panneau RSI(14) avec seuils 30 / 70
    """
    src = chart_df.reset_index(drop=True)
    src["Date"] = pd.to_datetime(src["DateStr"])
    has_ohlc = bool(src["HasOHLC"].iloc[0]) if "HasOHLC" in src.columns and not src.empty else True
    has_vol = show_volume and (src["Volume"].fillna(0).sum() > 0)

    y_min = float(src["Low"].min()) * 0.985
    y_max = float(src["High"].max()) * 1.015
    if show_bb and src["BB_Lower"].notna().any():
        y_min = min(y_min, float(src["BB_Lower"].dropna().min()) * 0.99)
        y_max = max(y_max, float(src["BB_Upper"].dropna().max()) * 1.01)

    color_scale = alt.Scale(domain=["Hausse", "Baisse"], range=["#26a69a", "#ef5350"])
    x_enc = alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b %y", labelColor="#94a3b8", gridColor="#1e293b"))
    zoom_x = alt.selection_interval(bind="scales", encodings=["x"])

    tooltip_fields = [
        alt.Tooltip("DateStr:N", title="Séance"),
        alt.Tooltip("Open:Q", title="Ouverture ($)", format=",.2f"),
        alt.Tooltip("High:Q", title="Plus haut ($)", format=",.2f"),
        alt.Tooltip("Low:Q", title="Plus bas ($)", format=",.2f"),
        alt.Tooltip("Close:Q", title="Clôture ($)", format=",.2f"),
        alt.Tooltip("Volume:Q", title="Volume", format=",.0f"),
        alt.Tooltip("RSI14:Q", title="RSI (14)", format=".1f"),
    ]

    layers = []

    if show_bb and src["BB_Upper"].notna().any():
        bb_band = alt.Chart(src.dropna(subset=["BB_Upper", "BB_Lower"])).mark_area(
            color="#38bdf8", opacity=0.10
        ).encode(
            x=x_enc,
            y=alt.Y("BB_Lower:Q", scale=alt.Scale(domain=[y_min, y_max])),
            y2="BB_Upper:Q",
        )
        bb_up = alt.Chart(src.dropna(subset=["BB_Upper"])).mark_line(
            color="#38bdf8", strokeWidth=1.0, strokeDash=[4, 3], opacity=0.6
        ).encode(x=x_enc, y="BB_Upper:Q")
        bb_lo = alt.Chart(src.dropna(subset=["BB_Lower"])).mark_line(
            color="#38bdf8", strokeWidth=1.0, strokeDash=[4, 3], opacity=0.6
        ).encode(x=x_enc, y="BB_Lower:Q")
        layers.extend([bb_band, bb_up, bb_lo])

    if has_ohlc:
        wicks = alt.Chart(src).mark_rule(strokeWidth=1.4).encode(
            x=x_enc,
            y=alt.Y("Low:Q", title=f"Cours {asset_name} ($)", scale=alt.Scale(domain=[y_min, y_max])),
            y2="High:Q",
            color=alt.Color("Direction:N", scale=color_scale, legend=None),
            tooltip=tooltip_fields,
        )
        bar_size = max(3, min(12, int(680 / max(len(src), 1))))
        bodies = alt.Chart(src).mark_bar(size=bar_size).encode(
            x=x_enc,
            y=alt.Y("Open:Q", scale=alt.Scale(domain=[y_min, y_max])),
            y2="Close:Q",
            color=alt.Color("Direction:N", scale=color_scale, legend=None),
            tooltip=tooltip_fields,
        )
        layers.extend([wicks, bodies])
    else:
        price_line = alt.Chart(src).mark_area(
            line={"color": "#38bdf8", "strokeWidth": 2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(56, 189, 248, 0.30)", offset=0),
                    alt.GradientStop(color="rgba(56, 189, 248, 0.02)", offset=1),
                ],
                x1=0, x2=0, y1=0, y2=1,
            ),
        ).encode(
            x=x_enc,
            y=alt.Y("Close:Q", title=f"Cours {asset_name} ($)", scale=alt.Scale(domain=[y_min, y_max])),
            tooltip=tooltip_fields,
        )
        layers.append(price_line)

    if show_sma:
        if src["SMA20"].notna().any():
            layers.append(
                alt.Chart(src.dropna(subset=["SMA20"])).mark_line(color="#f59e0b", strokeWidth=1.5).encode(
                    x=x_enc, y="SMA20:Q"
                )
            )
        if src["SMA50"].notna().any():
            layers.append(
                alt.Chart(src.dropna(subset=["SMA50"])).mark_line(color="#60a5fa", strokeWidth=1.5).encode(
                    x=x_enc, y="SMA50:Q"
                )
            )

    # Marqueurs d'ordres executes sur le graphique
    if trades:
        t_df = pd.DataFrame(trades)
        if not t_df.empty and "Actif" in t_df.columns:
            t_df = t_df[t_df["Actif"] == asset_name].copy()
        if not t_df.empty:
            t_df = t_df[t_df["Date"].isin(src["DateStr"])].copy()
        if not t_df.empty:
            price_lookup = src.set_index("DateStr")[["Low", "High"]].to_dict("index")
            t_df["Date"] = pd.to_datetime(t_df["Date"])
            t_df["MarkerY"] = [
                price_lookup[d]["Low"] * 0.992 if o == "ACHAT" else price_lookup[d]["High"] * 1.008
                for d, o in zip(t_df["Date"].dt.strftime("%Y-%m-%d"), t_df["Ordre"])
            ]
            buy_pts = t_df[t_df["Ordre"] == "ACHAT"]
            sell_pts = t_df[t_df["Ordre"] == "VENTE"]
            tr_tips = [
                alt.Tooltip("Ordre:N", title="Ordre"),
                alt.Tooltip("Prix_$:Q", title="Prix ($)", format=",.2f"),
                alt.Tooltip("Quantite:Q", title="Quantité", format=",.4f"),
                alt.Tooltip("Montant_Brut_$:Q", title="Montant ($)", format=",.2f"),
                alt.Tooltip("Motif:N", title="Motif"),
            ]
            if not buy_pts.empty:
                layers.append(
                    alt.Chart(buy_pts).mark_point(
                        shape="triangle-up", size=140, filled=True, color="#22c55e", stroke="#ffffff", strokeWidth=1
                    ).encode(x="Date:T", y="MarkerY:Q", tooltip=tr_tips)
                )
            if not sell_pts.empty:
                layers.append(
                    alt.Chart(sell_pts).mark_point(
                        shape="triangle-down", size=140, filled=True, color="#f43f5e", stroke="#ffffff", strokeWidth=1
                    ).encode(x="Date:T", y="MarkerY:Q", tooltip=tr_tips)
                )

    price_panel = (
        alt.layer(*layers)
        .add_params(zoom_x)
        .properties(height=360, title=f"{asset_name} — Chandeliers, Moyennes Mobiles (20/50), Bollinger & Ordres")
    )

    panels = [price_panel]

    if has_vol:
        vol_bar_size = max(3, min(12, int(680 / max(len(src), 1))))
        vol_panel = (
            alt.Chart(src)
            .mark_bar(size=vol_bar_size, opacity=0.75)
            .encode(
                x=x_enc,
                y=alt.Y("Volume:Q", title="Volume", axis=alt.Axis(format="~s", labelColor="#94a3b8")),
                color=alt.Color("Direction:N", scale=color_scale, legend=None),
                tooltip=[alt.Tooltip("DateStr:N", title="Séance"), alt.Tooltip("Volume:Q", title="Volume", format=",.0f")],
            )
            .properties(height=95)
        )
        panels.append(vol_panel)

    if show_rsi:
        rsi_base = alt.Chart(src).encode(x=x_enc)
        rsi_line = rsi_base.mark_line(color="#a855f7", strokeWidth=1.6).encode(
            y=alt.Y("RSI14:Q", title="RSI (14)", scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip("DateStr:N", title="Séance"), alt.Tooltip("RSI14:Q", title="RSI (14)", format=".1f")],
        )
        ref70 = alt.Chart(pd.DataFrame({"y": [70]})).mark_rule(color="#ef5350", strokeDash=[4, 4], opacity=0.7).encode(y="y:Q")
        ref30 = alt.Chart(pd.DataFrame({"y": [30]})).mark_rule(color="#26a69a", strokeDash=[4, 4], opacity=0.7).encode(y="y:Q")
        panels.append(alt.layer(rsi_line, ref70, ref30).properties(height=105))

    return (
        alt.vconcat(*panels, spacing=6)
        .configure(background="#0f172a")
        .configure_view(stroke="#1e293b", fill="#0f172a")
        .configure_axis(gridColor="#1e293b", domainColor="#334155", titleColor="#cbd5e1", labelColor="#94a3b8")
        .configure_title(color="#f8fafc", fontSize=14, anchor="start")
    )


def build_portfolio_equity_chart(portfolio: dict, current_equity: float, current_date: str):
    """Construit le graphique d'evolution de la valeur du portefeuille virtuel."""
    hist = list(portfolio.get("equity_history", []))
    init_cap = float(portfolio.get("initial_capital", 10_000.0))
    pts = [{"Etape": 0, "Label": "Départ", "Total_$": round(init_cap, 2), "Reference_$": round(init_cap, 2)}]
    for idx, h in enumerate(hist, start=1):
        pts.append({
            "Etape": idx,
            "Label": f"{h.get('Date', '')} (#{idx})",
            "Total_$": float(h["Total_Portefeuille_$"]),
            "Reference_$": round(init_cap, 2),
        })
    pts.append({
        "Etape": len(pts),
        "Label": f"Actuel ({current_date})",
        "Total_$": round(float(current_equity), 2),
        "Reference_$": round(init_cap, 2),
    })
    df_eq = pd.DataFrame(pts)
    y_min = min(df_eq["Total_$"].min(), init_cap) * 0.995
    y_max = max(df_eq["Total_$"].max(), init_cap) * 1.005

    eq_area = alt.Chart(df_eq).mark_area(
        line={"color": "#22c55e", "strokeWidth": 2.2},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(34, 197, 94, 0.30)", offset=0),
                alt.GradientStop(color="rgba(34, 197, 94, 0.02)", offset=1),
            ],
            x1=0, x2=0, y1=0, y2=1,
        ),
    ).encode(
        x=alt.X("Etape:Q", title="Opérations", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Total_$:Q", title="Valeur portefeuille ($)", scale=alt.Scale(domain=[y_min, y_max])),
        tooltip=[alt.Tooltip("Label:N", title="Moment"), alt.Tooltip("Total_$:Q", title="Valeur ($)", format=",.2f")],
    )
    ref_line = alt.Chart(df_eq).mark_line(color="#94a3b8", strokeDash=[4, 4]).encode(
        x="Etape:Q", y="Reference_$:Q"
    )
    return (
        alt.layer(eq_area, ref_line)
        .properties(height=210, title="Évolution du Portefeuille Virtuel vs Capital Initial")
        .configure(background="#0f172a")
        .configure_view(stroke="#1e293b", fill="#0f172a")
        .configure_axis(gridColor="#1e293b", domainColor="#334155", titleColor="#cbd5e1", labelColor="#94a3b8")
        .configure_title(color="#f8fafc", fontSize=13, anchor="start")
    )
