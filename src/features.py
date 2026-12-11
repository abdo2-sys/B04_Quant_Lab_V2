from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def build_causal_features(
    df_data: pd.DataFrame,
    df_risk: pd.DataFrame = None,
    target_ticker: str = "XLE",
    benchmark_ticker: str = "SPY",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Construit des variables explicatives 100 % causales (connues à la clôture t)
    pour prédire le rendement futur r_{t+1}. Compatible avec les données par défaut
    et tout dataset CSV importé par l'utilisateur dans Streamlit.
    """
    feat_df = pd.DataFrame(index=df_data.index)
    if "split" in df_data.columns:
        feat_df["split"] = df_data["split"]

    # Détection dynamique des colonnes selon le ticker actif ou CSV client
    ret_col = f"{target_ticker}_ret_log" if f"{target_ticker}_ret_log" in df_data.columns else [c for c in df_data.columns if c.endswith("_ret_log")][0]
    close_col = f"{target_ticker}_Close" if f"{target_ticker}_Close" in df_data.columns else [c for c in df_data.columns if c.endswith("_Close")][0]
    vol_col = f"{target_ticker}_Volume" if f"{target_ticker}_Volume" in df_data.columns else None

    r = df_data[ret_col]
    close = df_data[close_col]

    # 1. Cible à prédire : rendement à t+1 (uniquement pour évaluation / entraînement)
    feat_df["target_next_ret"] = r.shift(-1)

    # 2. Retards de rendements (Lags causaux)
    for lag in [0, 1, 2, 3, 5, 10]:
        feat_df[f"ret_lag_{lag}"] = r.shift(lag)

    # 3. Tendances et écarts aux moyennes mobiles (normalisés)
    for win in [5, 10, 20]:
        ma = close.rolling(win).mean()
        feat_df[f"price_to_ma_{win}"] = (close / ma) - 1.0
        feat_df[f"rolling_vol_{win}"] = r.rolling(win).std()

    # 4. Momentum RSI simplifié (14 jours) 100 % causal
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    feat_df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # 5. Dynamique du Volume relatif (si disponible)
    if vol_col and vol_col in df_data.columns:
        vol_ma20 = df_data[vol_col].rolling(20).mean().replace(0, np.nan)
        feat_df["rel_volume_20"] = (df_data[vol_col] / vol_ma20) - 1.0

    # 6. Contexte macro / Benchmark SPY (si présent dans le dataset)
    bench_ret_col = f"{benchmark_ticker}_ret_log"
    if bench_ret_col in df_data.columns and bench_ret_col != ret_col:
        r_bench = df_data[bench_ret_col]
        feat_df["bench_ret_lag_0"] = r_bench
        feat_df["bench_ret_lag_1"] = r_bench.shift(1)
        feat_df["spread_vs_bench"] = r - r_bench

    # 7. Intégration de la volatilité conditionnelle GARCH (D04) sans fuite
    if df_risk is not None and "garch_vol_next" in df_risk.columns:
        aligned_risk = df_risk.reindex(feat_df.index)
        feat_df["garch_vol_next"] = aligned_risk["garch_vol_next"]
        feat_df["var_95_pct"] = aligned_risk["var_95_pct"]

    exclude_cols = {"split", "target_next_ret"}
    feature_cols = [c for c in feat_df.columns if c not in exclude_cols]

    # Suppression des lignes initiales incomplètes dues aux fenêtres glissantes et de la dernière ligne sans cible
    feat_df = feat_df.dropna(subset=feature_cols + ["target_next_ret"]).copy()
    return feat_df, feature_cols


def scale_features_causal(
    feat_df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Ajuste StandardScaler UNIQUEMENT sur le Train (2018-2022) puis transforme
    Validation et Test avec les paramètres figés du Train (zéro fuite future).
    """
    scaled_df = feat_df.copy()
    scaler = StandardScaler()

    train_mask = scaled_df["split"] == "train"
    scaler.fit(scaled_df.loc[train_mask, feature_cols])
    scaled_df[feature_cols] = scaler.transform(scaled_df[feature_cols])

    return scaled_df, scaler