import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from arch import arch_model
from scipy.stats import norm
from statsmodels.stats.diagnostic import het_arch

warnings.filterwarnings("ignore")


def load_risk_config(config_path: str = "configs/risk_config.yaml") -> dict:
    """Charge la configuration gelée du module de risque."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_arch_lm_test(residuals: pd.Series, nlags: int = 5) -> dict:
    """
    Exécute le test d'effet ARCH (Lagrange Multiplier d'Engle) sur les résidus du Train.
    Prouve statistiquement la présence d'hétéroscédasticité conditionnelle (clusters de volatilité).
    """
    clean_res = residuals.dropna()
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(clean_res, nlags=nlags)
    return {
        "nlags": nlags,
        "lm_statistic": round(float(lm_stat), 4),
        "lm_pvalue": round(float(lm_pvalue), 6),
        "f_statistic": round(float(f_stat), 4),
        "f_pvalue": round(float(f_pvalue), 6),
        "arch_effect_detected_5pct": bool(lm_pvalue < 0.05),
    }


def compute_garch_risk_metrics(
    df_data: pd.DataFrame,
    df_preds: pd.DataFrame = None,
    residual_col: str = "resid_sarimax",
    target_daily_vol: float = 0.012,
    regime_quantile: float = 0.70,
    capital_initial: float = 100000.0,
) -> Tuple[pd.DataFrame, dict]:
    """
    Entraîne GARCH(1,1) uniquement sur le Train, prévoit la volatilité conditionnelle
    pas à pas (sans fuite future) sur toute la série, et calcule :
    - Volatilité conditionnelle prévue sigma_{t+1}
    - VaR 95% / 99% et Expected Shortfall (ES) en ratio et en USD
    - Régime de volatilité causal (Calme vs Turbulent) pour l'expérience B04 & Streamlit
    - Exposition maximale autorisée (Position Sizing dynamique)
    """
    # Compatibilité dataset client : si df_preds n'est pas fourni, on utilise directement les rendements centrés
    if df_preds is not None and residual_col in df_preds.columns:
        work_df = df_preds[["split", "actual_next_ret", residual_col]].copy()
        series_for_garch = work_df[residual_col]
    else:
        ret_col = [c for c in df_data.columns if c.endswith("_ret_log")][0]
        work_df = pd.DataFrame(index=df_data.index)
        work_df["split"] = df_data["split"] if "split" in df_data.columns else "train"
        work_df["actual_next_ret"] = df_data[ret_col].shift(-1)
        series_for_garch = df_data[ret_col] - df_data[ret_col].expanding().mean()
        work_df = work_df.dropna(subset=["actual_next_ret"])
        series_for_garch = series_for_garch.reindex(work_df.index)

    train_mask = work_df["split"] == "train"
    train_res = series_for_garch[train_mask].dropna()

    # 1. Test ARCH-LM sur les résidus du Train uniquement
    arch_test = run_arch_lm_test(train_res, nlags=5)

    # 2. Estimation GARCH(1,1) sur Train uniquement (mise à l'échelle x100 pour convergence numérique)
    scale = 100.0
    garch_train = arch_model(train_res * scale, vol="Garch", p=1, q=1, mean="Zero", dist="normal")
    res_train = garch_train.fit(disp="off")
    params = res_train.params

    # 3. Filtrage récursif causal sur l'ensemble de l'historique avec les paramètres figés du Train
    # Variance conditionnelle à la clôture t (connue à t) et prévision à t+1
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])

    eps_scaled = (series_for_garch * scale).values
    n = len(eps_scaled)
    cond_var_t = np.zeros(n)
    forecast_var_next = np.zeros(n)

    # Initialisation avec la variance inconditionnelle du Train
    uncond_var = float(np.var(train_res * scale))
    cond_var_t[0] = uncond_var
    forecast_var_next[0] = omega + alpha * (eps_scaled[0] ** 2) + beta * cond_var_t[0]

    for t in range(1, n):
        cond_var_t[t] = omega + alpha * (eps_scaled[t - 1] ** 2) + beta * cond_var_t[t - 1]
        forecast_var_next[t] = omega + alpha * (eps_scaled[t] ** 2) + beta * cond_var_t[t]

    # Retour à l'échelle naturelle des rendements
    sigma_next = np.sqrt(forecast_var_next) / scale

    risk_df = work_df[["split", "actual_next_ret"]].copy()
    risk_df["garch_vol_next"] = sigma_next
    risk_df["garch_vol_annualized"] = sigma_next * np.sqrt(252)

    # 4. VaR paramétrique normale et Expected Shortfall (perte positive exprimée en ratio)
    z_95 = norm.ppf(0.95)
    z_99 = norm.ppf(0.99)

    risk_df["var_95_pct"] = z_95 * risk_df["garch_vol_next"]
    risk_df["var_99_pct"] = z_99 * risk_df["garch_vol_next"]

    # Expected Shortfall (ES) = sigma * phi(z_alpha) / (1 - alpha)
    risk_df["es_95_pct"] = risk_df["garch_vol_next"] * (norm.pdf(z_95) / 0.05)
    risk_df["es_99_pct"] = risk_df["garch_vol_next"] * (norm.pdf(z_99) / 0.01)

    # Conversion en USD sur le capital initial (lisibilité client Streamlit)
    risk_df["var_95_usd"] = risk_df["var_95_pct"] * capital_initial
    risk_df["es_95_usd"] = risk_df["es_95_pct"] * capital_initial

    # 5. Détection causale de régime de volatilité (B04) basée UNIQUEMENT sur le quantile du Train
    vol_threshold = float(risk_df.loc[train_mask, "garch_vol_next"].quantile(regime_quantile))
    risk_df["volatility_regime"] = np.where(risk_df["garch_vol_next"] > vol_threshold, "Turbulent", "Calme")

    # 6. Position Sizing dynamique (poids max autorisé entre 0 % et 100 % selon le budget de risque)
    raw_weight = target_daily_vol / risk_df["garch_vol_next"].clip(lower=1e-5)
    risk_df["max_allowed_weight"] = raw_weight.clip(lower=0.0, upper=1.0)

    diagnostics = {
        "arch_lm_test_train": arch_test,
        "garch_1_1_params_train": {
            "omega": round(omega, 6),
            "alpha_1": round(alpha, 4),
            "beta_1": round(beta, 4),
            "persistence_alpha_plus_beta": round(alpha + beta, 4),
        },
        "regime_vol_threshold_daily_pct": round(vol_threshold * 100, 4),
        "target_daily_vol_pct": round(target_daily_vol * 100, 4),
    }

    return risk_df, diagnostics


def evaluate_risk_backtest(risk_df: pd.DataFrame) -> Dict[str, dict]:
    """
    Évalue la qualité des prévisions de risque hors échantillon :
    - Corrélation entre volatilité prévue et volatilité réalisée |r_{t+1}|
    - Taux de violation de la VaR 95 % (attendu ~ 5 %) et VaR 99 % (attendu ~ 1 %)
    """
    results = {}
    for split_name in ["train", "val", "test"]:
        sub = risk_df[risk_df["split"] == split_name].dropna()
        if sub.empty:
            continue

        # Une violation a lieu si la perte réelle (-actual_next_ret) dépasse la VaR prévue
        losses = -sub["actual_next_ret"]
        viol_95 = float((losses > sub["var_95_pct"]).mean() * 100)
        viol_99 = float((losses > sub["var_99_pct"]).mean() * 100)
        vol_corr = float(sub["garch_vol_next"].corr(sub["actual_next_ret"].abs()))

        results[split_name] = {
            "mean_predicted_daily_vol_pct": round(float(sub["garch_vol_next"].mean() * 100), 4),
            "mean_var_95_usd": round(float(sub["var_95_usd"].mean()), 2),
            "mean_es_95_usd": round(float(sub["es_95_usd"].mean()), 2),
            "var_95_violation_rate_pct": round(viol_95, 2),
            "var_99_violation_rate_pct": round(viol_99, 2),
            "corr_pred_vol_vs_abs_return": round(vol_corr, 4),
            "pct_days_turbulent_regime": round(float((sub["volatility_regime"] == "Turbulent").mean() * 100), 2),
            "mean_allowed_exposure_pct": round(float(sub["max_allowed_weight"].mean() * 100), 2),
        }

    return results