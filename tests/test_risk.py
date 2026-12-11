import pandas as pd
from src.data import load_frozen_data
from src.risk import compute_garch_risk_metrics


def test_garch_and_var_consistency():
    """Vérifie la positivité de la volatilité, ES >= VaR et les bornes d'exposition."""
    df_data, _ = load_frozen_data()
    df_preds = pd.read_parquet("data/processed/d03_predictions.parquet")

    risk_df, diag = compute_garch_risk_metrics(df_data, df_preds)

    assert not risk_df.empty
    assert (risk_df["garch_vol_next"] > 0).all(), "La volatilité GARCH doit être strictement positive."
    assert (risk_df["es_95_pct"] >= risk_df["var_95_pct"]).all(), "L'Expected Shortfall doit être >= VaR."
    assert (risk_df["var_99_pct"] >= risk_df["var_95_pct"]).all(), "La VaR 99% doit être >= VaR 95%."
    assert ((risk_df["max_allowed_weight"] >= 0.0) & (risk_df["max_allowed_weight"] <= 1.0)).all()
    assert diag["arch_lm_test_train"]["arch_effect_detected_5pct"] is True


def test_risk_works_on_custom_uploaded_data():
    """Vérifie que le module de risque fonctionne sans d03_predictions (dataset client)."""
    df_data, _ = load_frozen_data()
    risk_df, _ = compute_garch_risk_metrics(df_data, df_preds=None)
    assert "garch_vol_next" in risk_df.columns
    assert "volatility_regime" in risk_df.columns