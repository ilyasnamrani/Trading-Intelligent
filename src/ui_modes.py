"""
Module de gestion des 3 profils utilisateurs (Debutant, Intermediaire, Expert)
et de traduction en langage courant des indicateurs financiers/quantitatifs.
"""

import pandas as pd

USER_MODES = [
    "🌱 Débutant — Je découvre sans jargon",
    "🧭 Intermédiaire — J'explore les modèles",
    "🔬 Expert — Mes données & paramètres",
]

RISK_PROFILES = {
    "🛡️ Prudent (priorité à la sécurité)": {
        "theta_buy": 0.51,
        "min_expected_ret": 0.0004,
        "sigma_target": 0.0150,
        "var_limit": 0.0375,
        "desc": "Investit moins quand le marché s'agite et coupe rapidement l'exposition si le risque grimpe.",
    },
    "⚖️ Équilibré (recommandé)": {
        "theta_buy": 0.49,
        "min_expected_ret": 0.0002,
        "sigma_target": 0.0200,
        "var_limit": 0.0450,
        "desc": "Bon compromis entre recherche de gain et protection contre les fortes chutes.",
    },
    "🚀 Dynamique (plus offensif)": {
        "theta_buy": 0.48,
        "min_expected_ret": 0.0,
        "sigma_target": 0.0250,
        "var_limit": 0.0550,
        "desc": "Reste plus souvent investi pour capter les hausses, avec des variations plus marquées.",
    },
}

BEGINNER_GLOSSARY = [
    {
        "Terme technique": "Volatilité prévue (GARCH)",
        "En français simple": "Météo du marché / Niveau d'agitation",
        "Explication": "Indique si les prix risquent de faire de grands sauts demain (calme, agité ou tempête).",
    },
    {
        "Terme technique": "Value-at-Risk (VaR 95 %)",
        "En français simple": "Perte maximale habituelle (19 jours sur 20)",
        "Explication": "Dans 95 % des journées normales, votre perte sur une journée ne devrait pas dépasser ce montant.",
    },
    {
        "Terme technique": "Expected Shortfall (ES 95 %)",
        "En français simple": "Perte moyenne les « mauvais jours »",
        "Explication": "Si on tombe dans les 5 % pires journées de crise, c'est la perte moyenne à laquelle s'attendre.",
    },
    {
        "Terme technique": "Max Drawdown",
        "En français simple": "Pire chute temporaire vécue",
        "Explication": "La plus grosse baisse entre un sommet atteint par votre épargne et le creux avant qu'elle ne remonte.",
    },
    {
        "Terme technique": "Ratio de Sharpe",
        "En français simple": "Efficacité Gain / Stress",
        "Explication": "Mesure si le gain obtenu vaut les montagnes russes subies (au-dessus de 1,0 = bon équilibre).",
    },
    {
        "Terme technique": "Coupe-circuit & Cash",
        "En français simple": "Frein d'urgence (argent mis à l'abri)",
        "Explication": "Quand le danger est trop élevé, l'application retire l'argent du marché et le garde en liquide (0 risque).",
    },
]


def get_mode_key(mode_label: str) -> str:
    """Retourne la cle normalisee ('debutant', 'intermediaire', 'expert')."""
    low = mode_label.lower()
    if "débutant" in low or "debutant" in low:
        return "debutant"
    if "intermédiaire" in low or "intermediaire" in low:
        return "intermediaire"
    return "expert"


def describe_market_weather(sigma_pred: float, var_95: float, var_limit: float) -> dict:
    """Traduit la volatilite GARCH et la VaR en meteo de marche comprehensible."""
    if var_95 > var_limit or sigma_pred >= 0.025:
        return {
            "statut": "🔴 Tempête / Marché très agité",
            "niveau": "Eleve",
            "message": (
                f"Les mouvements récents sont forts (variation typique ≈ ±{sigma_pred*100:.1f} % / jour). "
                "Par prudence, le bouclier automatique protège le capital."
            ),
        }
    if sigma_pred >= 0.015:
        return {
            "statut": "🟠 Temps changeant / Vigilance",
            "niveau": "Modere",
            "message": (
                f"Le marché bouge modérément (≈ ±{sigma_pred*100:.1f} % / jour). "
                "L'application investit une part mesurée pour limiter les secousses."
            ),
        }
    return {
        "statut": "🟢 Ciel calme / Marché serein",
        "niveau": "Calme",
        "message": (
            f"Les variations quotidiennes restent faibles (≈ ±{sigma_pred*100:.1f} % / jour). "
            "Conditions favorables pour être investi."
        ),
    }


def explain_decision_plain(weight: float, sigma_pred: float, var_95: float, var_limit: float, signal_label: str) -> tuple:
    """Genere un titre et une phrase claire pour expliquer l'ordre du jour a un non-initie."""
    pct_invest = round(weight * 100.0, 1)
    pct_cash = round((1.0 - weight) * 100.0, 1)
    if weight <= 0.0:
        if "VAR" in signal_label or var_95 > var_limit:
            titre = "🛡️ Rester à l'abri (100 % en sécurité)"
            explication = (
                "Le risque de forte baisse dépasse le seuil de sécurité. "
                "L'application garde tout votre argent en liquide (0 % exposé) en attendant le retour au calme."
            )
        else:
            titre = "⏸️ Attendre (100 % en liquide)"
            explication = (
                "Les modèles n'identifient pas un gain potentiel suffisant pour compenser les frais de transaction. "
                "Mieux vaut ne pas acheter pour cette séance."
            )
    elif weight >= 0.99:
        titre = f"📈 Investir pleinement ({pct_invest:.0f} %)"
        explication = (
            "Les signaux sont positifs et le marché est suffisamment calme : "
            "l'application investit la quasi-totalité du capital."
        )
    else:
        titre = f"⚖️ Investir prudemment ({pct_invest:.0f} % investi / {pct_cash:.0f} % en sécurité)"
        explication = (
            f"La tendance prévue est positive, mais le marché bouge un peu (≈ ±{sigma_pred*100:.1f} % / jour). "
            f"L'application n'engage que {pct_invest:.0f} % et garde {pct_cash:.0f} % à l'abri."
        )
    return titre, explication


def rate_sharpe_plain(sharpe: float) -> str:
    """Traduit un ratio de Sharpe en appreciation intuitive."""
    if sharpe >= 1.5:
        return "Excellent équilibre gain / tranquillité"
    if sharpe >= 1.0:
        return "Bon équilibre gain / risque"
    if sharpe >= 0.4:
        return "Correct, quelques secousses"
    if sharpe >= 0.0:
        return "Modeste par rapport aux variations subies"
    return "Négatif sur la période"


def simplify_paper_journal(journal_df: pd.DataFrame, scale_factor: float = 1.0) -> pd.DataFrame:
    """Transforme le journal technique de Paper Trading en tableau lisible par un debutant."""
    decision_map = {
        "CASH": "Rester à l'abri (Liquide)",
        "CASH_VAR": "Frein d'urgence (Risque élevé)",
        "LONG_100%": "Investir au maximum",
        "LONG_GARCH": "Investir avec dose ajustée",
    }
    out = pd.DataFrame()
    out["Date"] = journal_df["Date"]
    out["Prix du marché ($)"] = journal_df["Prix_QQQ_$"]
    out["Conseil de l'IA"] = journal_df["Signal"].map(lambda s: decision_map.get(s, s))
    out["Part investie (%)"] = journal_df["Exposition_Cible_%"]
    out["Argent investi ($)"] = (journal_df["Position_QQQ_$"] * scale_factor).round(2)
    out["Argent en sécurité ($)"] = (journal_df["Liquidites_Cash_$"] * scale_factor).round(2)
    out["Gain / Perte du jour ($)"] = (journal_df["PnL_Seance_$"] * scale_factor).round(2)
    out["Total portefeuille ($)"] = (journal_df["Capital_Total_$"] * scale_factor).round(2)
    return out


def build_beginner_comparison_table(m_dyn: dict, m_fix: dict, m_bh: dict, user_capital: float) -> pd.DataFrame:
    """
    Construit un tableau comparatif Profit & Risque sans jargon financier
    (traduction de Capital, Rendement, Drawdown, VaR 95%, ES 95%, Sharpe et Frais).
    """
    rows = []
    for label, m in [
        ("🛡️ Stratégie IA + Bouclier Automatique", m_dyn),
        ("⚡ Stratégie IA (Sans Bouclier)", m_fix),
        ("💤 Laisser dormir sur le marché", m_bh),
    ]:
        gain = m["Capital_Final_$"] - user_capital
        var_usd = user_capital * (m["VaR95_Portf_%"] / 100.0)
        es_usd = user_capital * (m["ES95_Portf_%"] / 100.0)
        rows.append({
            "Approche": label,
            "Capital final ($)": round(m["Capital_Final_$"], 2),
            "Gain / Perte ($)": round(gain, 2),
            "Performance (%)": round(m["Rendement_Total_%"], 2),
            "Pire chute temporaire (%)": round(m["Max_Drawdown_%"], 2),
            "Perte max habituelle / jour ($)": round(-var_usd, 2),
            "Perte moyenne jour de crise ($)": round(-es_usd, 2),
            "Équilibre Gain / Stress": rate_sharpe_plain(m["Sharpe"]),
            "Frais de courtage ($)": round(m["Frais_Totaux_$"], 2),
        })
    return pd.DataFrame(rows)
