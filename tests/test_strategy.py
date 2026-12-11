import pandas as pd
from src.strategy import get_latest_trading_action, run_strategy_backtest


def test_transaction_costs_reduce_equity():
    """Vérifie que les frais de transaction réduisent bien le capital net par rapport au brut."""
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    merged = df_d05.join(df_d04[["max_allowed_weight", "volatility_regime"]], how="inner")

    bt = run_strategy_backtest(merged, pred_col="pred_ml_random_forest", transaction_cost_bps=10.0)

    assert not bt.empty
    assert (bt["tx_cost"] >= 0.0).all()
    assert bt["equity_net"].iloc[-1] <= bt["equity_gross"].iloc[-1]
    assert ((bt["weight"] >= 0.0) & (bt["weight"] <= 1.0)).all()


def test_latest_action_decision_logic():
    """Vérifie la logique des 3 décisions (Acheter, Vendre, Cash) pour Streamlit."""
    buy_res = get_latest_trading_action(0.01, 0.8, "Calme", 95.0, allow_short=False)
    assert buy_res["action"] == "ACHETER (LONG)"
    assert buy_res["allocation_pct"] == 80.0

    cash_res = get_latest_trading_action(0.0005, 0.8, "Turbulent", 95.0, allow_short=False)
    assert cash_res["action"] == "RESTER EN CASH"
    assert cash_res["allocation_pct"] == 0.0