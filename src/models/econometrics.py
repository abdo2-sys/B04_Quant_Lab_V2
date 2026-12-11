import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def load_econ_config(config_path: str = "configs/econometrics_config.yaml") -> dict:
    """Charge la configuration gelée du module économétrique."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_stationarity_adf(series: pd.Series) -> dict:
    """Exécute le test de Dickey-Fuller Augmenté (ADF) sur l'échantillon d'apprentissage."""
    clean_s = series.dropna()
    stat, p_value, lags, nobs, crit_vals, _ = adfuller(clean_s, autolag="AIC")
    return {
        "adf_statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "is_stationary_5pct": bool(p_value < 0.05),
        "critical_values": {k: round(float(v), 4) for k, v in crit_vals.items()},
    }


def select_best_arima_order(train_y: pd.Series, max_p: int = 3, max_q: int = 3, d: int = 0) -> Tuple[tuple, float]:
    """Sélectionne l'ordre (p, d, q) optimal uniquement sur le Train via critère AIC."""
    best_aic = np.inf
    best_order = (1, d, 0)

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = SARIMAX(train_y, order=(p, d, q), enforce_stationarity=False, enforce_invertibility=False)
                res = model.fit(disp=False)
                if res.aic < best_aic:
                    best_aic = float(res.aic)
                    best_order = (p, d, q)
            except Exception:
                continue

    return best_order, round(best_aic, 2)


def prepare_exogenous_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Construit les variables explicatives strictement retardées (connues à t pour prédire t+1).
    Si SPY est absent (dataset importé par le client), bascule automatiquement sur
    une variable interne retardée (volatilité glissante de l'actif).
    """
    exog = pd.DataFrame(index=df.index)
    # 1. Volatilité réalisée glissante à t (toujours disponible sur n'importe quel actif)
    exog["vol_5d_lag"] = df[target_col].rolling(5).std().fillna(df[target_col].std())

    # 2. Rendement de SPY connu à t (spécifique variante B04 si présent)
    if "SPY_ret_log" in df.columns and target_col != "SPY_ret_log":
        exog["spy_ret_lag"] = df["SPY_ret_log"]

    return exog


def generate_walk_forward_predictions(
    df: pd.DataFrame,
    target_col: str = "XLE_ret_log",
    ma_window: int = 20,
    max_p: int = 3,
    max_q: int = 3,
    seasonal_s: int = 5,
) -> Tuple[pd.DataFrame, dict]:
    """
    Entraîne sur Train, sélectionne les ordres sur Train, et génère des prévisions
    hors échantillon pas-à-pas (1-step ahead sans fuite temporelle) sur Train, Val et Test.
    """
    y = df[target_col].copy()
    exog = prepare_exogenous_features(df, target_col)

    train_mask = df["split"] == "train"
    train_y = y[train_mask]
    train_exog = exog[train_mask]

    # 1. Test de stationnarité sur Train
    adf_result = check_stationarity_adf(train_y)

    # 2. Sélection des ordres sur Train uniquement
    best_order, arima_aic = select_best_arima_order(train_y, max_p=max_p, max_q=max_q, d=0)

    # Test saisonnier (SARIMA) sur Train pour vérifier si la saisonnalité s=5 est justifiée
    sarima_order = (1, 0, 1, seasonal_s)
    sarima_fit = SARIMAX(
        train_y, order=best_order, seasonal_order=sarima_order,
        enforce_stationarity=False, enforce_invertibility=False
    ).fit(disp=False)
    sarima_aic = round(float(sarima_fit.aic), 2)
    seasonality_justified = bool(sarima_aic < arima_aic - 2.0)  # Règle de parcimonie AIC

    # Ajustement final des paramètres sur Train (sans jamais ré-estimer sur Test)
    arima_base = SARIMAX(
        y, order=best_order, enforce_stationarity=False, enforce_invertibility=False
    ).filter(SARIMAX(train_y, order=best_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).params)

    sarima_base = SARIMAX(
        y, order=best_order, seasonal_order=sarima_order, enforce_stationarity=False, enforce_invertibility=False
    ).filter(sarima_fit.params)

    sarimax_train_fit = SARIMAX(
        train_y, exog=train_exog, order=best_order, enforce_stationarity=False, enforce_invertibility=False
    ).fit(disp=False)
    sarimax_base = SARIMAX(
        y, exog=exog, order=best_order, enforce_stationarity=False, enforce_invertibility=False
    ).filter(sarimax_train_fit.params)

    # 3. Construction du DataFrame des prévisions alignées (prévision faite à t pour t+1)
    preds = pd.DataFrame(index=df.index)
    preds["split"] = df["split"]
    preds["actual_next_ret"] = y.shift(-1)  # Réalisation à t+1 (uniquement pour évaluation !)

    # Baselines naïves (calculées uniquement avec les données <= t)
    preds["pred_naive_zero"] = 0.0
    preds["pred_hist_mean"] = y.expanding().mean()
    preds["pred_ma20"] = y.rolling(ma_window).mean().fillna(0.0)

    # Prévisions économétriques à 1 pas (connu à t pour t+1)
    preds["pred_arima"] = arima_base.predict(start=0, end=len(y) - 1).shift(-1)
    preds["pred_sarima"] = sarima_base.predict(start=0, end=len(y) - 1).shift(-1)
    preds["pred_sarimax"] = sarimax_base.predict(start=0, end=len(y) - 1).shift(-1)

    # Extraction des résidus contemporains (connus à t) pour le module GARCH (D04)
    preds["resid_arima"] = y - arima_base.fittedvalues
    preds["resid_sarimax"] = y - sarimax_base.fittedvalues

    # On retire la dernière ligne où actual_next_ret est NaN
    preds = preds.dropna(subset=["actual_next_ret"])

    diagnostics = {
        "stationarity_adf_train": adf_result,
        "selected_arima_order": list(best_order),
        "arima_train_aic": arima_aic,
        "sarima_train_aic": sarima_aic,
        "seasonality_justified": seasonality_justified,
        "sarimax_train_aic": round(float(sarimax_train_fit.aic), 2),
        "exogenous_variables_used": list(exog.columns),
    }

    return preds, diagnostics


def evaluate_models_by_split(preds: pd.DataFrame) -> Dict[str, dict]:
    """Calcule RMSE, MAE et Précision Directionnelle (Hit Ratio) sur Train, Val et Test."""
    model_cols = [c for c in preds.columns if c.startswith("pred_")]
    results = {}

    for split_name in ["train", "val", "test"]:
        sub = preds[preds["split"] == split_name].dropna()
        if sub.empty:
            continue
        y_true = sub["actual_next_ret"].values
        results[split_name] = {}

        for m_col in model_cols:
            y_pred = sub[m_col].values
            rmse = float(root_mean_squared_error(y_true, y_pred))
            mae = float(mean_absolute_error(y_true, y_pred))
            # Précision directionnelle (signe correct hors prévision nulle)
            dir_acc = float(np.mean(np.sign(y_pred) == np.sign(y_true)))

            results[split_name][m_col] = {
                "rmse": round(rmse, 6),
                "mae": round(mae, 6),
                "directional_accuracy_pct": round(dir_acc * 100, 2),
            }

    return results