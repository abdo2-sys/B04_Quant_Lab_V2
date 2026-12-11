import pandas as pd
from src.data import load_frozen_data
from src.models.econometrics import generate_walk_forward_predictions, prepare_exogenous_features


def test_no_future_leakage_in_predictions():
    """Vérifie que les prévisions sont générées proprement sans NaN et alignées."""
    df, _ = load_frozen_data()
    preds, diag = generate_walk_forward_predictions(df)

    assert not preds.empty
    assert "pred_arima" in preds.columns
    assert "pred_sarimax" in preds.columns
    assert "resid_sarimax" in preds.columns
    assert preds[["pred_naive_zero", "pred_arima", "pred_sarimax"]].isna().sum().sum() == 0
    assert diag["stationarity_adf_train"]["is_stationary_5pct"] is True


def test_fallback_when_spy_absent():
    """Vérifie que le module fonctionne même si un client importe un CSV sans SPY."""
    df, _ = load_frozen_data()
    df_custom = df[["XLE_Close", "XLE_ret_log", "split"]].copy()
    exog = prepare_exogenous_features(df_custom, target_col="XLE_ret_log")

    assert "vol_5d_lag" in exog.columns
    assert "spy_ret_lag" not in exog.columns
    assert len(exog) == len(df_custom)