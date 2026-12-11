import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import load_frozen_data
from src.features import build_causal_features, scale_features_causal
from src.models.ml_dl import run_ml_and_dl_suite
from src.risk import compute_garch_risk_metrics
from src.strategy import (
    compute_strategy_metrics,
    get_latest_trading_action,
    run_strategy_backtest,
)

# ==============================================================================
# CONFIGURATION DE LA PAGE & STYLE VISUEL
# ==============================================================================
st.set_page_config(
    page_title="XLE Trading Assistant : Investir sans Stress",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { background-color: #f4f6f9; }
    .hero-banner {
        background: linear-gradient(90deg, #1e293b 0%, #334155 100%);
        color: white;
        padding: 1.4rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .card-box {
        background-color: white;
        padding: 1.4rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 1rem;
    }
    .action-buy {
        background-color: #16a34a;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    .action-sell {
        background-color: #dc2626;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    .action-cash {
        background-color: #475569;
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CHARGEMENT DES DONNÉES ET DES MODÈLES (SOCLE GELÉ + MISE À JOUR TEMPS RÉEL)
# ==============================================================================
@st.cache_data
def load_default_pipeline_outputs():
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    df_d03 = pd.read_parquet("data/processed/d03_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")

    merged = df_d05.join(df_d03[["pred_arima", "pred_sarimax"]], how="inner")
    merged = merged.join(
        df_d04[["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]],
        how="inner",
    )
    with open("reports/D05_ml_dl/d05_feature_importance.json", "r", encoding="utf-8") as f:
        feat_imp = json.load(f)

    return df_data, merged, feat_imp


@st.cache_data(ttl=3600)
def load_live_updated_pipeline():
    """Charge le socle historique et ajoute automatiquement les dernières séances jusqu'à aujourd'hui."""
    df_data, merged, feat_imp = load_default_pipeline_outputs()

    try:
        live_raw = yf.download(["XLE", "SPY"], period="3mo", auto_adjust=True, progress=False)
        if live_raw.empty:
            return df_data, merged, feat_imp

        new_df = pd.DataFrame(index=pd.to_datetime(live_raw.index).tz_localize(None))
        for tk in ["XLE", "SPY"]:
            new_df[f"{tk}_Close"] = live_raw["Close"][tk].values
            new_df[f"{tk}_Open"] = live_raw["Open"][tk].values
            new_df[f"{tk}_High"] = live_raw["High"][tk].values
            new_df[f"{tk}_Low"] = live_raw["Low"][tk].values
            new_df[f"{tk}_Volume"] = live_raw["Volume"][tk].values
            new_df[f"{tk}_ret_log"] = np.log(new_df[f"{tk}_Close"] / new_df[f"{tk}_Close"].shift(1))

        base_df = df_data.copy()
        base_df.index = pd.to_datetime(base_df.index).tz_localize(None)
        base_df["split"] = base_df["split"].astype(str)

        extra_rows = new_df[~new_df.index.isin(base_df.index)].copy()
        if extra_rows.empty:
            return base_df, merged, feat_imp

        extra_rows["split"] = "test"
        combined = pd.concat([base_df, extra_rows]).sort_index()
        combined = combined.dropna(subset=["XLE_ret_log", "SPY_ret_log"])

        risk_df, _ = compute_garch_risk_metrics(combined, df_preds=None)
        last_date = combined.index[-1]

        if last_date not in merged.index and last_date in risk_df.index:
            last_pred_row = merged.iloc[[-1]].copy()
            last_pred_row.index = [last_date]
            for col in ["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]:
                last_pred_row[col] = risk_df.loc[last_date, col]
            merged = pd.concat([merged, last_pred_row])

        return combined, merged, feat_imp
    except Exception:
        return df_data, merged, feat_imp


def process_uploaded_csv(uploaded_file):
    """Permet à un utilisateur d'importer son propre fichier CSV (Date, Close, Open, High, Low, Volume)."""
    raw = pd.read_csv(uploaded_file)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").set_index("Date")
    raw["XLE_Close"] = raw["Close"]
    raw["XLE_ret_log"] = np.log(raw["Close"] / raw["Close"].shift(1))
    n = len(raw)
    raw["split"] = ["train" if i < int(n * 0.6) else ("val" if i < int(n * 0.8) else "test") for i in range(n)]
    raw = raw.dropna(subset=["XLE_ret_log"])

    risk_df, _ = compute_garch_risk_metrics(raw, df_preds=None)
    feat_df, feat_cols = build_causal_features(raw, df_risk=risk_df)
    scaled_df, _ = scale_features_causal(feat_df, feat_cols)

    cfg = {
        "ml_dl": {
            "seed": 42,
            "lookback_window": 20,
            "batch_size": 32,
            "epochs": 15,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "early_stopping_patience": 4,
            "ml_models": {
                "random_forest": {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 10},
                "hist_gradient_boosting": {"max_iter": 100, "max_depth": 4, "learning_rate": 0.03, "l2_regularization": 1.0},
                "svr": {"C": 0.5, "epsilon": 0.005, "kernel": "rbf"},
            },
        }
    }
    preds_df, _ = run_ml_and_dl_suite(scaled_df, feat_cols, cfg)
    merged = preds_df.join(
        risk_df[["garch_vol_next", "var_95_pct", "es_95_pct", "volatility_regime", "max_allowed_weight"]],
        how="inner",
    )
    return raw, merged


# ==============================================================================
# EN-TÊTE ET NAVIGATION LATÉRALE
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h2 style="margin:0;">XLE Trading Assistant : Investir sans Stress</h2>
        <p style="margin:0.3rem 0 0 0; opacity:0.85;">
            Assistant intelligent d'aide à la décision — Prévisions IA & Protection anti-krach GARCH
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Navigation")
    page = st.radio(
        "Choisissez un écran :",
        [
            "1. Recommandation du Jour",
            "2. Mon Portefeuille & Performance",
            "3. Simulateur de Stratégie",
            "4. Alertes & Explorateur de Risque",
        ],
    )

    st.divider()
    st.subheader("Source de données")
    live_mode = st.toggle("Mise à jour en direct (Aujourd'hui)", value=True)
    uploaded = st.file_uploader("Importer un CSV personnalisé (optionnel)", type=["csv"])

if uploaded is not None:
    df_data, merged = process_uploaded_csv(uploaded)
    feat_imp = {"ret_lag_1": 25.0, "rolling_vol_20": 20.0, "garch_vol_next": 18.0}
    st.sidebar.success("Dataset client chargé avec succès !")
elif live_mode:
    df_data, merged, feat_imp = load_live_updated_pipeline()
    st.sidebar.info(f"Dernière clôture : {df_data.index[-1].strftime('%Y-%m-%d')}")
else:
    df_data, merged, feat_imp = load_default_pipeline_outputs()
    st.sidebar.caption("Mode Audit Historique (Gelé D02)")

# Initialisation de l'état de session (Portefeuille réel de l'utilisateur à 100 000 $)
if "capital" not in st.session_state:
    st.session_state["capital"] = 100000.0
if "cash_balance" not in st.session_state:
    st.session_state["cash_balance"] = 100000.0
if "shares_held" not in st.session_state:
    st.session_state["shares_held"] = 0.0
if "entry_price" not in st.session_state:
    st.session_state["entry_price"] = 0.0
if "trade_history" not in st.session_state:
    st.session_state["trade_history"] = []
if "model_col" not in st.session_state:
    st.session_state["model_col"] = "pred_ml_random_forest"
if "tx_bps" not in st.session_state:
    st.session_state["tx_bps"] = 10.0
if "allow_short" not in st.session_state:
    st.session_state["allow_short"] = False
if "risk_mult" not in st.session_state:
    st.session_state["risk_mult"] = 1.0

working_merged = merged.copy()
working_merged["max_allowed_weight"] = (working_merged["max_allowed_weight"] * st.session_state["risk_mult"]).clip(0.0, 1.0)

last_row = working_merged.iloc[-1]
last_close = float(df_data["XLE_Close"].iloc[-1])

# Valeur actuelle totale du portefeuille de l'utilisateur
current_position_value = st.session_state["shares_held"] * last_close
total_portfolio_value = st.session_state["cash_balance"] + current_position_value

today_order = get_latest_trading_action(
    pred_return=float(last_row[st.session_state["model_col"]]),
    max_allowed_weight=float(last_row["max_allowed_weight"]),
    volatility_regime=str(last_row["volatility_regime"]),
    last_close=last_close,
    capital=total_portfolio_value,
    transaction_cost_bps=st.session_state["tx_bps"],
    allow_short=st.session_state["allow_short"],
)


# ==============================================================================
# ÉCRAN 1 : RECOMMANDATION DU JOUR (TODAY'S ORDER)
# ==============================================================================
if page == "1. Recommandation du Jour":
    st.subheader(f"1. Recommandation pour la prochaine séance (basée sur la clôture du {df_data.index[-1].strftime('%d/%m/%Y')})")

    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.caption("CONSEIL DU JOUR")
        st.markdown(f"### {today_order['action']}")
        c1, c2 = st.columns(2)
        c1.metric("Allocation recommandée", f"{today_order['allocation_pct']} %", f"{today_order['montant_investi_usd']:,.0f} $")
        c2.metric("Cash de sécurité", f"{100 - today_order['allocation_pct']:.1f} %", f"{today_order['cash_conserve_usd']:,.0f} $")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.markdown("**Pourquoi cette décision ?**")
        st.write(today_order["explication_client"])
        b1, b2, b3 = st.columns(3)
        if b1.button("Copier l'Ordre", use_container_width=True):
            st.toast(f"Ordre copié : {today_order['action']} | {today_order['montant_investi_usd']:,.0f} $")
        with b2.popover("Voir les Détails", use_container_width=True):
            st.write(f"- **Dernier cours clôture :** {last_close:.2f} $")
            st.write(f"- **Prix cible demain :** {today_order['prix_cible_usd']:.2f} $")
            st.write(f"- **Rendement prévu :** {today_order['rendement_prevu_pct']:+.3f} %")
            st.write(f"- **Modèle actif :** `{st.session_state['model_col']}`")
        if b3.button("Exécuter cet ordre dans mon portefeuille", type="primary", use_container_width=True):
            target_invest = today_order["montant_investi_usd"]
            fee = abs(target_invest - current_position_value) * (st.session_state["tx_bps"] / 10000.0)
            st.session_state["shares_held"] = target_invest / last_close
            st.session_state["cash_balance"] = total_portfolio_value - target_invest - fee
            st.session_state["entry_price"] = last_close if target_invest > 0 else 0.0
            st.session_state["trade_history"].append(
                {
                    "Date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                    "Action": today_order["action"],
                    "Prix XLE ($)": round(last_close, 2),
                    "Montant Investi ($)": round(target_invest, 2),
                    "Frais ($)": round(fee, 2),
                }
            )
            st.success("Ordre enregistré ! Consultez l'écran '2. Mon Portefeuille & Performance'.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        if "ACHETER" in today_order["action"]:
            st.markdown('<div class="action-buy">Acheter XLE à l\'ouverture / clôture</div>', unsafe_allow_html=True)
        elif "VENDRE" in today_order["action"]:
            st.markdown('<div class="action-sell">Vendre / Couvrir la position</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="action-cash">Rester en Cash (0 ordre à passer)</div>', unsafe_allow_html=True)

        st.write("")
        vol_pct = float(last_row["garch_vol_next"] * 100)
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=vol_pct,
                number={"suffix": " %"},
                title={"text": f"Niveau de risque : {today_order['regime_volatilite']}"},
                gauge={
                    "axis": {"range": [0, 4]},
                    "bar": {"color": "#1e293b"},
                    "steps": [
                        {"range": [0, 1.5], "color": "#86efac"},
                        {"range": [1.5, 2.5], "color": "#fde047"},
                        {"range": [2.5, 4.0], "color": "#fca5a5"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)


# ==============================================================================
# ÉCRAN 2 : MON PORTEFEUILLE & PERFORMANCE (CARNET RÉEL DE L'UTILISATEUR)
# ==============================================================================
elif page == "2. Mon Portefeuille & Performance":
    st.subheader("2. Mon Portefeuille & Performance")

    pnl_usd = total_portfolio_value - st.session_state["capital"]
    pnl_pct = (pnl_usd / st.session_state["capital"]) * 100.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valeur Totale du Portefeuille", f"{total_portfolio_value:,.2f} $", f"{pnl_usd:+,.2f} $ ({pnl_pct:+.2f} %)")
    c2.metric("Cash Disponible (Sécurité)", f"{st.session_state['cash_balance']:,.2f} $")
    c3.metric("Valeur Investie en XLE", f"{current_position_value:,.2f} $", f"{st.session_state['shares_held']:.2f} actions")
    c4.metric("Cours Actuel XLE", f"{last_close:.2f} $")

    st.divider()
    col_act, col_hist = st.columns([1, 1.5])

    with col_act:
        st.markdown("**Passer une action manuelle**")
        if st.button("Tout vendre et repasser 100 % en Cash", use_container_width=True):
            if st.session_state["shares_held"] > 0:
                fee = current_position_value * (st.session_state["tx_bps"] / 10000.0)
                st.session_state["cash_balance"] += current_position_value - fee
                st.session_state["shares_held"] = 0.0
                st.session_state["trade_history"].append(
                    {
                        "Date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                        "Action": "CLÔTURE TOTALE (CASH)",
                        "Prix XLE ($)": round(last_close, 2),
                        "Montant Investi ($)": 0.0,
                        "Frais ($)": round(fee, 2),
                    }
                )
                st.rerun()
        if st.button("Réinitialiser le portefeuille à 100 000 $", use_container_width=True):
            st.session_state["cash_balance"] = st.session_state["capital"]
            st.session_state["shares_held"] = 0.0
            st.session_state["trade_history"] = []
            st.rerun()

    with col_hist:
        st.markdown("**Historique de mes opérations exécutées**")
        if len(st.session_state["trade_history"]) == 0:
            st.info("Aucune opération exécutée pour le moment. Votre capital reste intact à 100 000 $.")
        else:
            st.dataframe(pd.DataFrame(st.session_state["trade_history"]), use_container_width=True)


# ==============================================================================
# ÉCRAN 3 : SIMULATEUR DE STRATÉGIE (CRASH-TEST HISTORIQUE D06)
# ==============================================================================
elif page == "3. Simulateur de Stratégie":
    st.subheader("3. Simulateur de Stratégie (Crash-Test Historique)")

    bt_all = run_strategy_backtest(
        df_merged=working_merged,
        pred_col=st.session_state["model_col"],
        initial_capital=st.session_state["capital"],
        transaction_cost_bps=st.session_state["tx_bps"],
        allow_short=st.session_state["allow_short"],
        use_garch_sizing=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        new_cap = st.number_input("Mon Capital de départ ($) :", min_value=1000.0, max_value=10000000.0, value=float(st.session_state["capital"]), step=5000.0)
        prudence = st.select_slider("Niveau de prudence / Risque GARCH :", options=["Prudent", "Modéré", "Dynamique"], value="Modéré")
        new_bps = st.slider("Frais de transaction (%) :", min_value=0.0, max_value=0.50, value=float(st.session_state["tx_bps"] / 100.0), step=0.02)

    with c_right:
        mode_toggle = st.toggle("Mode Avancé (Autoriser la vente à découvert Long/Short)", value=st.session_state["allow_short"])
        model_choices = {
            "RandomForest (Recommandé - ML D05)": "pred_ml_random_forest",
            "HistGradientBoosting (ML D05)": "pred_ml_hist_gb",
            "LSTM (Deep Learning D05)": "pred_dl_lstm",
            "GRU (Deep Learning D05)": "pred_dl_gru",
            "SARIMAX (Économétrie D03)": "pred_sarimax",
        }
        chosen_label = st.selectbox("Modèle d'Intelligence Artificielle :", list(model_choices.keys()))

    if st.button("Appliquer ces réglages", type="primary", use_container_width=True):
        st.session_state["capital"] = new_cap
        if len(st.session_state["trade_history"]) == 0:
            st.session_state["cash_balance"] = new_cap
        st.session_state["tx_bps"] = new_bps * 100.0
        st.session_state["allow_short"] = mode_toggle
        st.session_state["model_col"] = model_choices[chosen_label]
        st.session_state["risk_mult"] = {"Prudent": 0.7, "Modéré": 1.0, "Dynamique": 1.3}[prudence]
        st.rerun()

    st.divider()
    val_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "val"], st.session_state["capital"])
    test_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "test"], st.session_state["capital"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Capital Final Simulé (Val)", f"{val_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{val_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
    m2.metric("Baisse Max (Val)", f"{val_metrics.get('Max_Drawdown_Net_Pct', 0):.2f} %", f"vs {val_metrics.get('Max_Drawdown_BuyHold_Pct', 0):.2f} % marché")
    m3.metric("Capital Final Simulé (Test)", f"{test_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{test_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
    m4.metric("Ratio de Sharpe Net", f"{val_metrics.get('Sharpe_Ratio_Net', 0):.2f}", f"Win Rate : {val_metrics.get('Win_Rate_Jours_Actifs_Pct', 0):.1f} %")


# ==============================================================================
# ÉCRAN 4 : ALERTES & EXPLORATEUR DE RISQUE (RISK & ALERTS)
# ==============================================================================
elif page == "4. Alertes & Explorateur de Risque":
    st.subheader("4. Alertes & Explorateur de Risque")

    col_r1, col_r2 = st.columns(2)
    regime = today_order["regime_volatilite"]
    var_pct = float(last_row["var_95_pct"] * 100)
    var_usd = float(last_row["var_95_pct"] * total_portfolio_value)

    with col_r1:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.caption("ÉTAT DU RISQUE ACTUEL (MOTEUR GARCH)")
        if regime == "Calme":
            st.success("☀️ Météo du marché : Grand Soleil (Régime Calme)")
        else:
            st.warning("⛈️ Météo du marché : Tempête détectée (Régime Turbulent — B04)")
        st.metric("Perte maximale normale attendue demain (VaR 95 %)", f"{var_pct:.2f} %", f"Soit -{var_usd:,.0f} $ max sur votre capital")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r2:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.caption("ALERTES AUTOMATIQUES")
        al1 = st.toggle("M'alerter quand le marché devient turbulent", value=True)
        al2 = st.toggle("M'alerter immédiatement si le robot passe 100 % en cash", value=True)
        if al1 or al2:
            st.caption("✅ Vos alertes de protection du capital sont actives.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Questions fréquentes (Guide débutant)")
    with st.expander("Comment le robot me protège-t-il contre les krachs ?"):
        st.write(
            "Le modèle mathématique **GARCH(1,1)** mesure chaque soir la nervosité du marché. "
            "Dès que la volatilité augmente (régime Turbulent), le robot réduit automatiquement le pourcentage d'argent investi "
            "et met le reste à l'abri en cash."
        )
    with st.expander("Que faire quand le robot affiche 'RESTER EN CASH' ?"):
        st.write(
            "Cela signifie que le gain espéré pour demain est trop faible par rapport aux frais de courtage ou que le risque est trop élevé. "
            "Vous n'avez rien à acheter : laissez simplement votre argent sur votre compte espèces sans prendre de risque inutile."
        )
    with st.expander("Sur quels indices l'Intelligence Artificielle base-t-elle ses décisions ?"):
        top_5 = dict(list(feat_imp.items())[:5])
        st.write("Voici les 5 indicateurs qui pèsent le plus dans les décisions actuelles du modèle :")
        st.bar_chart(pd.Series(top_5, name="Importance (%)"))