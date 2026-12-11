import numpy as np
import pandas as pd
import yaml

from src.data import load_frozen_data
from src.features import build_causal_features, scale_features_causal
from src.models.ml_dl import create_sequences


def test_causal_features_no_future_leakage():
    """Vérifie que modifier le futur n'altère pas les features du passé."""
    df_data, _ = load_frozen_data()
    df_risk = pd.read_parquet("data/processed/d04_risk.parquet")

    feat_1, cols = build_causal_features(df_data, df_risk)

    # Perturbation artificielle des prix dans le futur (2025-2026)
    df_modified = df_data.copy()
    df_modified.loc[df_modified.index >= "2025-01-01", "XLE_Close"] *= 5.0
    df_modified.loc[df_modified.index >= "2025-01-01", "XLE_ret_log"] += 0.5

    feat_2, _ = build_causal_features(df_modified, df_risk)

    # Toutes les features strictement antérieures à fin 2024 doivent rester identiques
    past_1 = feat_1.loc[feat_1.index < "2024-12-30", cols]
    past_2 = feat_2.loc[feat_2.index < "2024-12-30", cols]
    pd.testing.assert_frame_equal(past_1, past_2)


def test_sequence_shapes_and_scaling():
    """Vérifie la normalisation causale et la forme 3D des tenseurs Deep Learning."""
    with open("configs/ml_dl_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df_data, _ = load_frozen_data()
    feat_df, cols = build_causal_features(df_data)
    scaled_df, _ = scale_features_causal(feat_df, cols)

    # Moyenne ~ 0 sur le Train uniquement
    train_means = scaled_df.loc[scaled_df["split"] == "train", cols].mean().abs()
    assert (train_means < 1e-6).all()

    lookback = cfg["ml_dl"]["lookback_window"]
    X_seq, y_seq, _, _ = create_sequences(
        scaled_df[cols].values,
        scaled_df["target_next_ret"].values,
        scaled_df["split"].values,
        scaled_df.index,
        lookback,
    )
    assert X_seq.ndim == 3
    assert X_seq.shape[1] == lookback
    assert X_seq.shape[2] == len(cols)
    assert len(X_seq) == len(y_seq)