import numpy as np
import pandas as pd
import pytest

from src.data import load_frozen_data
from src.features import build_causal_features, scale_features_causal
from src.risk import compute_garch_risk_metrics
from src.strategy import (
    compute_strategy_metrics,
    get_latest_trading_action,
    run_strategy_backtest,
)


def test_no_temporal_leakage_in_splits():
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    train_end = df_data[df_data["split"] == "train"].index.max()
    val_start = df_data[df_data["split"] == "val"].index.min()
    val_end = df_data[df_data["split"] == "val"].index.max()
    test_start = df_data[df_data["split"] == "test"].index.min()

    assert train_end < val_start, "Fuite temporelle détectée entre Train et Validation !"
    assert val_end < test_start, "Fuite temporelle détectée entre Validation et Test !"


def test_causal_features_and_scaling_no_lookahead():
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    risk_df, _ = compute_garch_risk_metrics(df_data, df_preds=None)
    feat_df, feat_cols = build_causal_features(df_data, df_risk=risk_df)
    scaled_df, scaler = scale_features_causal(feat_df, feat_cols)

    assert len(feat_cols) >= 15
    assert not scaled_df[feat_cols].isna().any().any(), "Des NaN subsistent après mise à l'échelle !"
    # Vérifie que le scaler a été ajusté uniquement sur la taille du Train
    n_train = (feat_df["split"] == "train").sum()
    assert scaler.n_samples_seen_ == n_train


def test_garch_risk_bounds_and_regimes():
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    risk_df, stats = compute_garch_risk_metrics(df_data, df_preds=None)

    assert "arch_lm_test_train" in stats
    assert (risk_df["max_allowed_weight"] >= 0.0).all()
    assert (risk_df["max_allowed_weight"] <= 1.0).all()
    assert set(risk_df["volatility_regime"].dropna().unique()).issubset({"Calme", "Turbulent"})


def test_strategy_transaction_costs_and_decision_card():
    df_d03 = pd.read_parquet("data/processed/d03_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")

    merged = df_d05.join(df_d03[["pred_sarimax"]], how="inner").join(
        df_d04[["max_allowed_weight", "volatility_regime"]], how="inner"
    )
    bt = run_strategy_backtest(
        df_merged=merged,
        pred_col="pred_ml_random_forest",
        initial_capital=100000.0,
        transaction_cost_bps=10.0,
        allow_short=False,
        use_garch_sizing=True,
    )
    metrics = compute_strategy_metrics(bt[bt["split"] == "test"], 100000.0)
    assert metrics["Capital_Final_Net_USD"] > 0

    card = get_latest_trading_action(
        pred_return=0.008,
        max_allowed_weight=0.75,
        volatility_regime="Calme",
        last_close=90.0,
        capital=100000.0,
        transaction_cost_bps=10.0,
    )
    assert "ACHETER" in card["action"]
    assert np.isclose(card["montant_investi_usd"], 75000.0)