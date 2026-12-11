import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sys.path.append(str(Path(__file__).resolve().parent.parent))



from src.data import load_frozen_data
from src.models.econometrics import (
    evaluate_models_by_split,
    generate_walk_forward_predictions,
    load_econ_config,
)


def main():
    econ_cfg = load_econ_config("configs/econometrics_config.yaml")
    df, _ = load_frozen_data("configs/data_config.yaml")

    out_dir = Path(econ_cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Entraînement et génération des prévisions (Baselines, ARIMA, SARIMA, SARIMAX)...")
    preds, diagnostics = generate_walk_forward_predictions(
        df=df,
        target_col=econ_cfg["target"]["column"],
        ma_window=econ_cfg["baselines"]["ma_window"],
        max_p=econ_cfg["arima_search"]["max_p"],
        max_q=econ_cfg["arima_search"]["max_q"],
        seasonal_s=econ_cfg["arima_search"]["seasonal_period"],
    )

    print("2. Évaluation des métriques hors échantillon (Train / Validation / Test)...")
    metrics_by_split = evaluate_models_by_split(preds)

    # Analyse spécifique B04 : Dégradation en régime de forte volatilité (Test + Val)
    oos = preds[preds["split"].isin(["val", "test"])].copy()
    vol_20d = df["XLE_ret_log"].rolling(20).std().reindex(oos.index)
    high_vol_mask = vol_20d > vol_20d.median()

    regime_comparison = {
        "low_volatility_rmse": {
            "arima": round(float(np.sqrt(np.mean((oos.loc[~high_vol_mask, "actual_next_ret"] - oos.loc[~high_vol_mask, "pred_arima"]) ** 2))), 6),
            "sarimax": round(float(np.sqrt(np.mean((oos.loc[~high_vol_mask, "actual_next_ret"] - oos.loc[~high_vol_mask, "pred_sarimax"]) ** 2))), 6),
        },
        "high_volatility_rmse": {
            "arima": round(float(np.sqrt(np.mean((oos.loc[high_vol_mask, "actual_next_ret"] - oos.loc[high_vol_mask, "pred_arima"]) ** 2))), 6),
            "sarimax": round(float(np.sqrt(np.mean((oos.loc[high_vol_mask, "actual_next_ret"] - oos.loc[high_vol_mask, "pred_sarimax"]) ** 2))), 6),
        },
    }

    # Sauvegarde des prévisions et résidus (servira pour D04 GARCH et Streamlit)
    pred_path = Path(econ_cfg["paths"]["predictions_file"])
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(pred_path)

    # Sauvegarde du rapport structuré D03
    rapport_d03 = {
        "diagnostics_econometriques": diagnostics,
        "metriques_par_split": metrics_by_split,
        "analyse_regimes_B04": regime_comparison,
        "conclusion_scientifique": (
            "Saisonnalité hebdomadaire rejetée par parcimonie AIC."
            if not diagnostics["seasonality_justified"]
            else "Saisonnalité hebdomadaire retenue."
        ),
    }

    report_path = Path(econ_cfg["paths"]["report_json"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rapport_d03, f, indent=4, ensure_ascii=False)
    print(f"Rapport D03 sauvegardé : {report_path}")

    # Génération du graphique comparatif sur le jeu de Validation + Test
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2, 1]})

    test_sub = preds[preds["split"] == "test"].tail(120)
    ax1.plot(test_sub.index, test_sub["actual_next_ret"] * 100, label="Rendement Réel XLE (%)", color="black", alpha=0.6, linewidth=1)
    ax1.plot(test_sub.index, test_sub["pred_arima"] * 100, label="Prévision ARIMA (%)", color="#1f78b4", linewidth=1.3)
    ax1.plot(test_sub.index, test_sub["pred_sarimax"] * 100, label="Prévision SARIMAX + SPY (%)", color="#d95f02", linewidth=1.3)
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_title("Livrable D03 : Prévisions ARIMA vs SARIMAX sur les 120 dernières séances du Test", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Rendement (%)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Graphique barres RMSE sur Validation vs Test
    models = ["pred_naive_zero", "pred_ma20", "pred_arima", "pred_sarima", "pred_sarimax"]
    labels = ["Naïf (0)", "MA(20)", "ARIMA", "SARIMA", "SARIMAX"]
    val_rmse = [metrics_by_split["val"][m]["rmse"] * 100 for m in models]
    test_rmse = [metrics_by_split["test"][m]["rmse"] * 100 for m in models]

    x = np.arange(len(labels))
    width = 0.35
    ax2.bar(x - width / 2, val_rmse, width, label="Validation (2023-2024)", color="#7570b3")
    ax2.bar(x + width / 2, test_rmse, width, label="Test (2025-2026)", color="#e7298a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("RMSE (%)")
    ax2.set_title("Comparaison des erreurs hors échantillon (RMSE en %)", fontsize=11)
    ax2.legend()
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = Path(econ_cfg["paths"]["figure_file"])
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figure D03 sauvegardée : {fig_path}")

    # Génération des graphiques ACF et PACF sur l'échantillon d'apprentissage (Train uniquement)
    train_series = df.loc[df["split"] == "train", econ_cfg["target"]["column"]].dropna()

    fig_acf, (ax_acf, ax_pacf) = plt.subplots(1, 2, figsize=(13, 5))
    plot_acf(train_series, lags=20, ax=ax_acf, color="#1f78b4")
    ax_acf.set_title("ACF des rendements XLE (Train : 2018-2022)", fontsize=11, fontweight="bold")
    ax_acf.set_xlabel("Retards (Lags)")
    ax_acf.grid(True, linestyle="--", alpha=0.4)

    plot_pacf(train_series, lags=20, ax=ax_pacf, color="#d95f02", method="ywm")
    ax_pacf.set_title("PACF des rendements XLE (Train : 2018-2022)", fontsize=11, fontweight="bold")
    ax_pacf.set_xlabel("Retards (Lags)")
    ax_pacf.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    acf_fig_path = out_dir / "d03_acf_pacf_train.png"
    plt.savefig(acf_fig_path, dpi=150)
    plt.close()
    print(f"Figure ACF/PACF sauvegardée : {acf_fig_path}")


if __name__ == "__main__":
    main()