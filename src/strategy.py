from typing import Dict, Tuple
import numpy as np
import pandas as pd
import yaml


def load_strategy_config(config_path: str = "configs/strategy_config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_strategy_backtest(
    df_merged: pd.DataFrame,
    pred_col: str,
    initial_capital: float = 100000.0,
    transaction_cost_bps: float = 10.0,
    signal_threshold_mult: float = 1.5,
    allow_short: bool = False,
    use_garch_sizing: bool = True,
) -> pd.DataFrame:
    """
    Simule une stratégie de trading 100 % causale :
    - À la clôture t, le modèle prédit r_{t+1} (pred_col) et GARCH fournit max_allowed_weight.
    - Si |r_{t+1}| dépasse le seuil lié aux frais, on prend position pour la séance t+1.
    - Les frais sont facturés sur chaque variation de poids |w_t - w_{t-1}|.
    """
    bt = df_merged[["split", "actual_next_ret", pred_col]].copy()
    if "max_allowed_weight" in df_merged.columns and use_garch_sizing:
        bt["max_weight"] = df_merged["max_allowed_weight"].clip(0.0, 1.0)
    else:
        bt["max_weight"] = 1.0

    if "volatility_regime" in df_merged.columns:
        bt["volatility_regime"] = df_merged["volatility_regime"]

    cost_rate = transaction_cost_bps / 10000.0
    threshold = signal_threshold_mult * cost_rate

    pred_ret = bt[pred_col].values
    max_w = bt["max_weight"].values
    n = len(bt)

    raw_signal = np.zeros(n)
    target_weight = np.zeros(n)

    for t in range(n):
        if pred_ret[t] > threshold:
            raw_signal[t] = 1.0
            target_weight[t] = 1.0 * max_w[t]
        elif pred_ret[t] < -threshold and allow_short:
            raw_signal[t] = -1.0
            target_weight[t] = -1.0 * max_w[t]
        else:
            raw_signal[t] = 0.0
            target_weight[t] = 0.0

    bt["signal"] = raw_signal
    bt["weight"] = target_weight

    # Turnover (variation de position) : à t=0, on part de 0 % investi (100 % cash)
    prev_weight = np.roll(target_weight, 1)
    prev_weight[0] = 0.0
    turnover = np.abs(target_weight - prev_weight)
    bt["turnover"] = turnover

    # Rendement brut et net de la séance t+1 (associé à la décision prise à la clôture t)
    bt["gross_strategy_ret"] = bt["weight"] * bt["actual_next_ret"]
    bt["tx_cost"] = bt["turnover"] * cost_rate
    bt["net_strategy_ret"] = bt["gross_strategy_ret"] - bt["tx_cost"]

    # Courbes de capital cumulées (base 100 000 $)
    bt["equity_net"] = initial_capital * (1.0 + bt["net_strategy_ret"]).cumprod()
    bt["equity_gross"] = initial_capital * (1.0 + bt["gross_strategy_ret"]).cumprod()
    bt["equity_buy_hold"] = initial_capital * (1.0 + bt["actual_next_ret"]).cumprod()

    # Drawdown relatif (perte depuis le dernier plus haut historique)
    bt["drawdown_net"] = (bt["equity_net"] / bt["equity_net"].cummax()) - 1.0
    bt["drawdown_bh"] = (bt["equity_buy_hold"] / bt["equity_buy_hold"].cummax()) - 1.0

    return bt


def compute_strategy_metrics(bt_split: pd.DataFrame, initial_capital: float = 100000.0) -> dict:
    """Calcule les indicateurs financiers complets d'un segment (Validation ou Test)."""
    if bt_split.empty:
        return {}

    n_days = len(bt_split)
    net_rets = bt_split["net_strategy_ret"]
    gross_rets = bt_split["gross_strategy_ret"]
    bh_rets = bt_split["actual_next_ret"]

    # Recalcul de l'équité sur le segment isolé (base initial_capital au début du split)
    eq_net = initial_capital * (1.0 + net_rets).cumprod()
    eq_gross = initial_capital * (1.0 + gross_rets).cumprod()
    eq_bh = initial_capital * (1.0 + bh_rets).cumprod()

    total_ret_net = float((eq_net.iloc[-1] / initial_capital) - 1.0)
    total_ret_gross = float((eq_gross.iloc[-1] / initial_capital) - 1.0)
    total_ret_bh = float((eq_bh.iloc[-1] / initial_capital) - 1.0)

    ann_factor = 252.0 / max(n_days, 1)
    cagr_net = float((1.0 + total_ret_net) ** ann_factor - 1.0)
    cagr_bh = float((1.0 + total_ret_bh) ** ann_factor - 1.0)

    vol_net = float(net_rets.std() * np.sqrt(252))
    vol_bh = float(bh_rets.std() * np.sqrt(252))

    sharpe_net = float((net_rets.mean() * 252) / vol_net) if vol_net > 1e-8 else 0.0
    sharpe_bh = float((bh_rets.mean() * 252) / vol_bh) if vol_bh > 1e-8 else 0.0

    # Ratio de Sortino (pénalise uniquement la volatilité négative)
    downside_std = float(net_rets[net_rets < 0].std() * np.sqrt(252))
    sortino_net = float((net_rets.mean() * 252) / downside_std) if downside_std > 1e-8 else 0.0

    dd_net = float(((eq_net / eq_net.cummax()) - 1.0).min())
    dd_bh = float(((eq_bh / eq_bh.cummax()) - 1.0).min())

    active_days = bt_split[bt_split["weight"].abs() > 0]
    win_rate = float((active_days["net_strategy_ret"] > 0).mean() * 100) if len(active_days) > 0 else 0.0
    n_trades = int((bt_split["turnover"] > 1e-4).sum())

    return {
        "Capital_Final_Net_USD": round(float(eq_net.iloc[-1]), 2),
        "Capital_Final_BuyHold_USD": round(float(eq_bh.iloc[-1]), 2),
        "Rendement_Total_Net_Pct": round(total_ret_net * 100, 2),
        "Rendement_Total_Brut_Pct": round(total_ret_gross * 100, 2),
        "Rendement_BuyHold_Pct": round(total_ret_bh * 100, 2),
        "CAGR_Net_Pct": round(cagr_net * 100, 2),
        "CAGR_BuyHold_Pct": round(cagr_bh * 100, 2),
        "Sharpe_Ratio_Net": round(sharpe_net, 3),
        "Sharpe_Ratio_BuyHold": round(sharpe_bh, 3),
        "Sortino_Ratio_Net": round(sortino_net, 3),
        "Max_Drawdown_Net_Pct": round(dd_net * 100, 2),
        "Max_Drawdown_BuyHold_Pct": round(dd_bh * 100, 2),
        "Win_Rate_Jours_Actifs_Pct": round(win_rate, 2),
        "Nombre_Changements_Position": n_trades,
        "Exposition_Moyenne_Pct": round(float(bt_split["weight"].abs().mean() * 100), 2),
    }


def get_latest_trading_action(
    pred_return: float,
    max_allowed_weight: float,
    volatility_regime: str,
    last_close: float,
    capital: float = 100000.0,
    transaction_cost_bps: float = 10.0,
    signal_threshold_mult: float = 1.5,
    allow_short: bool = False,
) -> Dict[str, object]:
    """
    Fonction prête pour l'onglet '01 - Today's Recommendation' de Streamlit :
    traduit les chiffres bruts en ordre clair pour un utilisateur non-expert.
    """
    cost_rate = transaction_cost_bps / 10000.0
    threshold = signal_threshold_mult * cost_rate
    target_price = last_close * np.exp(pred_return)

    if pred_return > threshold:
        action = "ACHETER (LONG)"
        alloc_pct = round(float(max_allowed_weight * 100), 1)
        invested_usd = round(capital * max_allowed_weight, 2)
        reason = (
            f"Le gain attendu (+{pred_return*100:.2f} %) dépasse le seuil de rentabilité après frais "
            f"(+{threshold*100:.2f} %). Le moteur de risque GARCH (régime {volatility_regime}) "
            f"autorise une exposition de {alloc_pct} %."
        )
    elif pred_return < -threshold and allow_short:
        action = "VENDRE (SHORT)"
        alloc_pct = round(float(max_allowed_weight * 100), 1)
        invested_usd = round(capital * max_allowed_weight, 2)
        reason = (
            f"Une baisse significative ({pred_return*100:.2f} %) est anticipée au-delà des frais. "
            f"Position vendeuse plafonnée à {alloc_pct} % en régime {volatility_regime}."
        )
    else:
        action = "RESTER EN CASH"
        alloc_pct = 0.0
        invested_usd = 0.0
        reason = (
            f"Le mouvement prévu ({pred_return*100:+.2f} %) est insuffisant pour couvrir les frais "
            f"et le risque en régime {volatility_regime}. Protection du capital en liquidités."
        )

    return {
        "action": action,
        "allocation_pct": alloc_pct,
        "montant_investi_usd": invested_usd,
        "cash_conserve_usd": round(capital - invested_usd, 2),
        "rendement_prevu_pct": round(float(pred_return * 100), 3),
        "prix_cible_usd": round(float(target_price), 2),
        "regime_volatilite": volatility_regime,
        "explication_client": reason,
    }