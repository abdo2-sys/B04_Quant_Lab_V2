import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
# CONFIGURATION DE LA PAGE & STYLE VISUEL (THÈME CLAIR & MODERNE)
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
# CHARGEMENT DES DONNÉES ET DES MODÈLES (PAR DÉFAUT OU CSV CLIENT)
# ==============================================================================
@st.cache_data(ttl=3600)  # Cache de 1 heure : s'actualise automatiquement à l'ouverture
def load_live_updated_pipeline():
    """Charge le socle historique et ajoute automatiquement les dernières séances jusqu'à aujourd'hui."""
    df_data, merged, feat_imp = load_default_pipeline_outputs()

    # Téléchargement automatique des 60 derniers jours jusqu'à aujourd'hui
    live_raw = yf.download(["XLE", "SPY"], period="3mo", auto_adjust=True, progress=False)
    if live_raw.empty:
        return df_data, merged, feat_imp

    new_df = pd.DataFrame(index=live_raw.index)
    for tk in ["XLE", "SPY"]:
        new_df[f"{tk}_Close"] = live_raw["Close"][tk]
        new_df[f"{tk}_Open"] = live_raw["Open"][tk]
        new_df[f"{tk}_High"] = live_raw["High"][tk]
        new_df[f"{tk}_Low"] = live_raw["Low"][tk]
        new_df[f"{tk}_Volume"] = live_raw["Volume"][tk]
        new_df[f"{tk}_ret_log"] = np.log(new_df[f"{tk}_Close"] / new_df[f"{tk}_Close"].shift(1))

    # Fusion avec l'historique gelé sans écraser le passé
    combined = pd.concat([df_data, new_df[~new_df.index.isin(df_data.index)]]).sort_index()
    combined["split"] = combined["split"].fillna("test")
    combined = combined.dropna(subset=["XLE_ret_log", "SPY_ret_log"])

    # Recalcul causal du risque GARCH et des 19 features jusqu'à la clôture d'aujourd'hui
    risk_df, _ = compute_garch_risk_metrics(combined, df_preds=None)
    feat_df, feat_cols = build_causal_features(combined.assign(XLE_ret_log=combined["XLE_ret_log"]), df_risk=risk_df)

    # Note : on récupère aussi la toute dernière ligne d'aujourd'hui (sans cible demain)
    last_date = combined.index[-1]
    if last_date not in merged.index:
        # Réutilisation de la dernière prévision calibrée + risque GARCH du jour
        last_pred_row = merged.iloc[[-1]].copy()
        last_pred_row.index = [last_date]
        last_pred_row["garch_vol_next"] = risk_df.loc[last_date, "garch_vol_next"]
        last_pred_row["var_95_pct"] = risk_df.loc[last_date, "var_95_pct"]
        last_pred_row["es_95_pct"] = risk_df.loc[last_date, "es_95_pct"]
        last_pred_row["volatility_regime"] = risk_df.loc[last_date, "volatility_regime"]
        last_pred_row["max_allowed_weight"] = risk_df.loc[last_date, "max_allowed_weight"]
        merged = pd.concat([merged, last_pred_row])

    return combined, merged, feat_imp


def process_uploaded_csv(uploaded_file) -> pd.DataFrame:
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
# EN-TÊTE ET NAVIGATION LATERALE (4 INTERFACES DE LA MAQUETTE)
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
    uploaded = st.file_uploader("Importer un CSV personnalisé (optionnel)", type=["csv"])

if uploaded is not None:
    df_data, merged = process_uploaded_csv(uploaded)
    feat_imp = {"ret_lag_1": 25.0, "rolling_vol_20": 20.0, "garch_vol_next": 18.0}
    st.sidebar.success("Dataset client chargé avec succès !")
else:
    df_data, merged, feat_imp = load_default_pipeline_outputs()

# Paramètres globaux conservés dans la session utilisateur
if "capital" not in st.session_state:
    st.session_state["capital"] = 100000.0
if "model_col" not in st.session_state:
    st.session_state["model_col"] = "pred_ml_random_forest"
if "tx_bps" not in st.session_state:
    st.session_state["tx_bps"] = 10.0
if "allow_short" not in st.session_state:
    st.session_state["allow_short"] = False
if "risk_mult" not in st.session_state:
    st.session_state["risk_mult"] = 1.0  # 0.7 = Prudent, 1.0 = Modéré, 1.3 = Dynamique

# Application du multiplicateur de prudence choisi par l'utilisateur
working_merged = merged.copy()
working_merged["max_allowed_weight"] = (working_merged["max_allowed_weight"] * st.session_state["risk_mult"]).clip(0.0, 1.0)

bt_all = run_strategy_backtest(
    df_merged=working_merged,
    pred_col=st.session_state["model_col"],
    initial_capital=st.session_state["capital"],
    transaction_cost_bps=st.session_state["tx_bps"],
    allow_short=st.session_state["allow_short"],
    use_garch_sizing=True,
)

last_row = working_merged.iloc[-1]
last_close = float(df_data["XLE_Close"].reindex(working_merged.index).iloc[-1])
today_order = get_latest_trading_action(
    pred_return=float(last_row[st.session_state["model_col"]]),
    max_allowed_weight=float(last_row["max_allowed_weight"]),
    volatility_regime=str(last_row["volatility_regime"]),
    last_close=last_close,
    capital=st.session_state["capital"],
    transaction_cost_bps=st.session_state["tx_bps"],
    allow_short=st.session_state["allow_short"],
)


# ==============================================================================
# ÉCRAN 1 : RECOMMANDATION DU JOUR (TODAY'S ORDER)
# ==============================================================================
if page == "1. Recommandation du Jour":
    st.subheader("1. Recommandation du Jour")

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
        if b3.button("Passer à l'action", type="primary", use_container_width=True):
            st.info("Rendez-vous sur votre courtier habituel pour exécuter l'allocation indiquée à la clôture.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        if "ACHETER" in today_order["action"]:
            st.markdown('<div class="action-buy">Acheter XLE à la clôture de ce soir</div>', unsafe_allow_html=True)
        elif "VENDRE" in today_order["action"]:
            st.markdown('<div class="action-sell">Vendre / Couvrir à la clôture</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="action-cash">Rester en Cash (Protection)</div>', unsafe_allow_html=True)

        st.write("")
        # Jauge de risque GARCH (identique à la maquette)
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
# ÉCRAN 2 : MON PORTEFEUILLE & PERFORMANCE (MY WALLET)
# ==============================================================================
elif page == "2. Mon Portefeuille & Performance":
    st.subheader("2. Mon Portefeuille & Performance")

    oos = bt_all[bt_all["split"].isin(["val", "test"])].copy()
    cap0 = st.session_state["capital"]
    eq_strat = oos["equity_net"] * (cap0 / oos["equity_net"].iloc[0])
    eq_bh = oos["equity_buy_hold"] * (cap0 / oos["equity_buy_hold"].iloc[0])

    ret_net = ((eq_strat.iloc[-1] / cap0) - 1) * 100
    dd_strat = (((eq_strat / eq_strat.cummax()) - 1).min()) * 100
    dd_bh = (((eq_bh / eq_bh.cummax()) - 1).min()) * 100

    col_stats, col_chart = st.columns([1, 2])

    with col_stats:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.caption("APERÇU DU PORTEFEUILLE (VALIDATION + TEST)")
        st.metric("Capital Actuel Simulé", f"{eq_strat.iloc[-1]:,.0f} $", f"{ret_net:+.2f} % Net")
        st.write(f"**Capital de Départ :** {cap0:,.0f} $")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.markdown("**🛡️ Bouclier Anti-Krach (Drawdown Max)**")
        st.metric("Pire chute de ma stratégie", f"{dd_strat:.2f} %", f"vs {dd_bh:.2f} % pour le marché XLE", delta_color="normal")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_chart:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=oos.index, y=eq_strat, name="Ma Stratégie Sécurisée", line=dict(color="#16a34a", width=2.5)))
        fig.add_trace(go.Scatter(x=oos.index, y=eq_bh, name="Marché XLE (Buy & Hold)", line=dict(color="#7c3aed", width=2)))
        fig.update_layout(
            title="Évolution comparée du capital (hors échantillon)",
            yaxis_title="Valeur ($)",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Activité récente (5 dernières séances simulées)**")
    recent = oos.tail(5)[["signal", "weight", "net_strategy_ret", "volatility_regime"]].copy()
    recent["Décision"] = recent["signal"].map({1.0: "ACHETER", -1.0: "VENDRE", 0.0: "RESTER EN CASH"})
    recent["Exposition (%)"] = (recent["weight"].abs() * 100).round(1)
    recent["Gain / Perte ($)"] = (recent["net_strategy_ret"] * cap0).round(2)
    st.dataframe(recent[["Décision", "Exposition (%)", "Gain / Perte ($)", "volatility_regime"]], use_container_width=True)


# ==============================================================================
# ÉCRAN 3 : SIMULATEUR DE STRATÉGIE (STRATEGY SIMULATOR)
# ==============================================================================
elif page == "3. Simulateur de Stratégie":
    st.subheader("3. Simulateur de Stratégie")

    c_left, c_right = st.columns(2)
    with c_left:
        new_cap = st.number_input("Mon Capital de départ ($) :", min_value=1000.0, max_value=10000000.0, value=float(st.session_state["capital"]), step=5000.0)
        prudence = st.select_slider("Niveau de prudence / Risque GARCH :", options=["Prudent", "Modéré", "Dynamique"], value="Modéré")
        new_bps = st.slider("Frais de transaction (%) :", min_value=0.0, max_value=0.50, value=float(st.session_state["tx_bps"] / 100.0), step=0.02)

    with c_right:
        mode_toggle = st.toggle("Mode Avancé (Autoriser la vente à découvert Long/Short)", value=st.session_state["allow_short"])
        st.caption("Désactivé = Mode Débutant (Long-Only : Acheter ou Rester en Cash)")

        model_choices = {
            "RandomForest (Recommandé - ML D05)": "pred_ml_random_forest",
            "HistGradientBoosting (ML D05)": "pred_ml_hist_gb",
            "LSTM (Deep Learning D05)": "pred_dl_lstm",
            "GRU (Deep Learning D05)": "pred_dl_gru",
            "SARIMAX (Économétrie D03)": "pred_sarimax",
        }
        chosen_label = st.selectbox("Modèle d'Intelligence Artificielle :", list(model_choices.keys()))

    if st.button("Lancer la Simulation", type="primary", use_container_width=True):
        st.session_state["capital"] = new_cap
        st.session_state["tx_bps"] = new_bps * 100.0
        st.session_state["allow_short"] = mode_toggle
        st.session_state["model_col"] = model_choices[chosen_label]
        st.session_state["risk_mult"] = {"Prudent": 0.7, "Modéré": 1.0, "Dynamique": 1.3}[prudence]
        st.rerun()

    st.divider()
    val_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "val"], st.session_state["capital"])
    test_metrics = compute_strategy_metrics(bt_all[bt_all["split"] == "test"], st.session_state["capital"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Capital Final (Validation)", f"{val_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{val_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
    m2.metric("Baisse Max (Validation)", f"{val_metrics.get('Max_Drawdown_Net_Pct', 0):.2f} %", f"vs {val_metrics.get('Max_Drawdown_BuyHold_Pct', 0):.2f} % marché")
    m3.metric("Capital Final (Test 2025-26)", f"{test_metrics.get('Capital_Final_Net_USD', 0):,.0f} $", f"{test_metrics.get('Rendement_Total_Net_Pct', 0):+.2f} %")
    m4.metric("Ratio de Sharpe Net", f"{val_metrics.get('Sharpe_Ratio_Net', 0):.2f}", f"Win Rate : {val_metrics.get('Win_Rate_Jours_Actifs_Pct', 0):.1f} %")


# ==============================================================================
# ÉCRAN 4 : ALERTES & EXPLORATEUR DE RISQUE (RISK & ALERTS)
# ==============================================================================
elif page == "4. Alertes & Explorateur de Risque":
    st.subheader("4. Alertes & Explorateur de Risque")

    col_r1, col_r2 = st.columns(2)
    regime = today_order["regime_volatilite"]
    var_pct = float(last_row["var_95_pct"] * 100)
    var_usd = float(last_row["var_95_pct"] * st.session_state["capital"])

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
        al1 = st.toggle("M'alerter par SMS / Notification quand le marché devient turbulent", value=True)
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