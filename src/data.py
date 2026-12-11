import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml
import yfinance as yf


def load_config(config_path: str = "configs/data_config.yaml") -> dict:
    """Charge la configuration gelée des données."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_and_snapshot(config: dict, save_raw: bool = True) -> Tuple[pd.DataFrame, dict]:
    """
    Télécharge les données OHLCV journalières ajustées pour XLE et SPY via yfinance,
    et enregistre un snapshot local daté pour la reproductibilité.
    """
    tickers = [config["market"]["primary_ticker"], config["market"]["benchmark_ticker"]]
    start_date = config["splits"]["train_start"]
    end_date = (pd.to_datetime(config["splits"]["test_end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    raw_df = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval=config["market"]["frequency"],
        auto_adjust=config["market"]["auto_adjust"],
        group_by="ticker",
        progress=False,
    )

    if raw_df.empty:
        raise ValueError("Aucune donnée téléchargée depuis yfinance. Vérifiez la connexion ou les tickers.")

    raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)
    raw_df.index.name = "Date"
    raw_df = raw_df.sort_index()

    acquisition_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")

    metadata = {
        "acquisition_timestamp_utc": acquisition_ts,
        "source": config["market"]["source"],
        "tickers": tickers,
        "frequency": config["market"]["frequency"],
        "timezone": config["market"]["timezone"],
        "auto_adjust": config["market"]["auto_adjust"],
        "start_date_actual": str(raw_df.index.min().date()),
        "end_date_actual": str(raw_df.index.max().date()),
        "total_rows": int(len(raw_df)),
    }

    if save_raw:
        raw_dir = Path(config["paths"]["raw_dir"])
        raw_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = raw_dir / f"XLE_SPY_snapshot_{date_tag}.parquet"
        raw_df.to_parquet(snapshot_path)
        metadata["raw_snapshot_file"] = str(snapshot_path)

    return raw_df, metadata


def run_quality_audit(raw_df: pd.DataFrame, tickers: list) -> Dict[str, dict]:
    """
    Exécute les contrôles qualité : valeurs manquantes, doublons,
    cohérence OHLC, volumes nuls et variations extrêmes (> 25%).
    """
    audit_report = {
        "duplicate_dates": int(raw_df.index.duplicated().sum()),
        "date_min": str(raw_df.index.min().date()),
        "date_max": str(raw_df.index.max().date()),
        "total_trading_days": int(len(raw_df)),
        "assets": {},
    }

    for ticker in tickers:
        df_t = raw_df[ticker].copy()
        ret = df_t["Close"].pct_change()

        invalid_ohlc = int(((df_t["High"] < df_t["Low"]) | (df_t["Close"] <= 0) | (df_t["Open"] <= 0)).sum())
        zero_volume = int((df_t["Volume"] <= 0).sum())
        extreme_jumps = int((ret.abs() > 0.25).sum())

        audit_report["assets"][ticker] = {
            "missing_values": df_t.isna().sum().to_dict(),
            "invalid_ohlc_rows": invalid_ohlc,
            "zero_or_negative_volume_days": zero_volume,
            "extreme_daily_moves_gt_25pct": extreme_jumps,
            "min_close": round(float(df_t["Close"].min()), 4),
            "max_close": round(float(df_t["Close"].max()), 4),
        }

    return audit_report


def prepare_and_freeze_dataset(raw_df: pd.DataFrame, metadata: dict, config: dict) -> pd.DataFrame:
    """
    Synchronise XLE et SPY, calcule les rendements (simples et logarithmiques),
    assigne les splits temporels étanches et sauvegarde le dataset gelé.
    """
    p_ticker = config["market"]["primary_ticker"]
    b_ticker = config["market"]["benchmark_ticker"]

    df = pd.DataFrame(index=raw_df.index)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[f"{p_ticker}_{col}"] = raw_df[p_ticker][col]
        df[f"{b_ticker}_{col}"] = raw_df[b_ticker][col]

    df = df[~df.index.duplicated(keep="first")].sort_index()
    # 2. Imputation causale (ffill = dernier prix connu à t-1, jamais le futur)
    price_cols = [c for c in df.columns if not c.endswith("_Volume")]
    vol_cols = [c for c in df.columns if c.endswith("_Volume")]
    df[price_cols] = df[price_cols].ffill()
    df[vol_cols] = df[vol_cols].fillna(0)

    df = df.dropna()

    # Rendements contemporains connus à la clôture t
    df[f"{p_ticker}_ret_simple"] = df[f"{p_ticker}_Close"].pct_change()
    df[f"{p_ticker}_ret_log"] = np.log(df[f"{p_ticker}_Close"] / df[f"{p_ticker}_Close"].shift(1))

    df[f"{b_ticker}_ret_simple"] = df[f"{b_ticker}_Close"].pct_change()
    df[f"{b_ticker}_ret_log"] = np.log(df[f"{b_ticker}_Close"] / df[f"{b_ticker}_Close"].shift(1))

    df = df.dropna()

    # Découpage temporel étanche
    splits = config["splits"]
    df["split"] = "out_of_scope"
    df.loc[splits["train_start"] : splits["train_end"], "split"] = "train"
    df.loc[splits["val_start"] : splits["val_end"], "split"] = "val"
    df.loc[splits["test_start"] : splits["test_end"], "split"] = "test"

    processed_dir = Path(config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    frozen_path = Path(config["paths"]["frozen_snapshot"])
    meta_path = Path(config["paths"]["metadata_file"])

    df.to_parquet(frozen_path)
    metadata["frozen_rows"] = int(len(df))
    metadata["split_counts"] = df["split"].value_counts().to_dict()

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return df


def load_frozen_data(config_path: str = "configs/data_config.yaml") -> Tuple[pd.DataFrame, dict]:
    """Charge les données gelées localement sans requête réseau."""
    config = load_config(config_path)
    df = pd.read_parquet(config["paths"]["frozen_snapshot"])
    with open(config["paths"]["metadata_file"], "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return df, metadata

def clean_uploaded_data(uploaded_df: pd.DataFrame, ticker_name: str = "CUSTOM") -> pd.DataFrame:
    """Nettoie automatiquement n'importe quel fichier CSV/Excel importé par l'utilisateur."""
    df = uploaded_df.copy()
    # 1. Normalisation des dates et tri chronologique
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # 2. Suppression des lignes aberrantes (High < Low ou prix <= 0)
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]

    # 3. Imputation causale des trous ponctuels (dernier prix connu de la veille)
    price_cols = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]
    df[price_cols] = df[price_cols].ffill()
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].fillna(0)

    # 4. Calcul des rendements et suppression de la 1ère ligne
    df[f"{ticker_name}_ret_simple"] = df["Close"].pct_change()
    df[f"{ticker_name}_ret_log"] = np.log(df["Close"] / df["Close"].shift(1))
    return df.dropna()