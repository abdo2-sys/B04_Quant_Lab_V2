import pandas as pd
import pytest
from src.data import load_frozen_data, run_quality_audit


def test_frozen_data_loads_offline():
    """Vérifie que le snapshot gelé se charge localement et n'est pas vide."""
    df, metadata = load_frozen_data()
    assert not df.empty, "Le dataset gelé est vide."
    assert "XLE_Close" in df.columns
    assert "SPY_Close" in df.columns
    assert "acquisition_timestamp_utc" in metadata


def test_no_missing_values_or_duplicates():
    """Vérifie l'absence totale de NaN et de dates dupliquées."""
    df, _ = load_frozen_data()
    assert df.isna().sum().sum() == 0, "Des valeurs manquantes (NaN) subsistent."
    assert df.index.duplicated().sum() == 0, "Des dates en doublon ont été détectées."
    assert df.index.is_monotonic_increasing, "L'index temporel n'est pas trié chronologiquement."


def test_ohlc_integrity():
    """Vérifie la cohérence physique des prix OHLC et des volumes."""
    df, _ = load_frozen_data()
    for ticker in ["XLE", "SPY"]:
        assert (df[f"{ticker}_High"] >= df[f"{ticker}_Low"]).all()
        assert (df[f"{ticker}_Close"] > 0).all()
        assert (df[f"{ticker}_Volume"] > 0).all()


def test_strict_temporal_splits():
    """Garantit l'étanchéité chronologique stricte entre Train, Validation et Test."""
    df, _ = load_frozen_data()
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train.index.max() < val.index.min(), "Fuite temporelle entre Train et Validation !"
    assert val.index.max() < test.index.min(), "Fuite temporelle entre Validation et Test !"