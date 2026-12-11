import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import load_frozen_data
from src.features import build_causal_features, scale_features_causal
from src.models.ml_dl import evaluate_ml_dl_and_b04_regimes, run_ml_and_dl_suite


def main():
    with open("configs/ml_dl_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Chargement des données gelées (D02), prévisions D03 et risque GARCH (D04)...")
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    df_d03 = pd.read_parquet("data/processed/d03_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")

    print("2. Ingénierie de caractéristiques causales & normalisation sans fuite...")
    feat_df, feature_cols = build_causal_features(df_data=df_data, df_risk=df_d04)
    scaled_df, _ = scale_features_causal(feat_df, feature_cols)

    print("3. Entraînement et prévision des 3 modèles ML et 3 modèles DL...")
    d05_preds, feature_importance = run_ml_and_dl_suite(scaled_df, feature_cols, cfg)

    # Sauvegarde des prévisions D05 pour le D06 et l'application Streamlit
    preds_out = Path(cfg["paths"]["predictions_output_file"])
    preds_out.parent.mkdir(parents=True, exist_ok=True)
    d05_preds.to_parquet(preds_out)

    # Fusion D03 + D04 + D05 pour comparaison unifiée et réponse à la question B04
    merged = d05_preds.join(df_d03[["pred_arima", "pred_sarimax", "pred_naive_zero"]], how="inner")
    merged = merged.join(df_d04[["volatility_regime", "garch_vol_next"]], how="inner")

    all_models = [
        "pred_naive_zero",
        "pred_arima",
        "pred_sarimax",
        "pred_ml_random_forest",
        "pred_ml_hist_gb",
        "pred_ml_svr",
        "pred_dl_lstm",
        "pred_dl_gru",
        "pred_dl_conv1d_bigru",
    ]

    metrics_by_split, b04_analysis = evaluate_ml_dl_and_b04_regimes(merged, all_models)

    # Sélection automatique du meilleur modèle non-linéaire (ML/DL) sur la Validation
    val_scores = metrics_by_split["val"]
    ml_dl_names = [m for m in all_models if m.startswith(("pred_ml_", "pred_dl_"))]
    best_nonlinear = min(ml_dl_names, key=lambda m: val_scores[m]["RMSE"])

    # Sauvegarde de l'explicabilité (Feature Importance) pour Streamlit
    with open(cfg["paths"]["feature_importance_file"], "w", encoding="utf-8") as f:
        json.dump(feature_importance, f, indent=4, ensure_ascii=False)

    # Rapport JSON complet D05
    rapport_d05 = {
        "meilleur_modele_non_lineaire_val": best_nonlinear,
        "features_utilisees": feature_cols,
        "top_5_features_importantes_pct": dict(list(feature_importance.items())[:5]),
        "metriques_comparatives_d03_vs_d05": metrics_by_split,
        "experience_b04_calme_vs_turbulent": b04_analysis,
    }

    report_path = Path(cfg["paths"]["report_json"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rapport_d05, f, indent=4, ensure_ascii=False)
    print(f"Rapport D05 sauvegardé : {report_path}")

    # Graphique scientifique B04 : Dégradation RMSE en régime Calme vs Turbulent
    labels = [
        "ARIMA\n(Linéaire)",
        "SARIMAX\n(Linéaire)",
        "RandomForest\n(ML)",
        "HistGB\n(ML)",
        "SVR\n(ML)",
        "LSTM\n(DL)",
        "GRU\n(DL)",
        "Conv1D-BiGRU\n(DL)",
    ]
    keys = [
        "pred_arima",
        "pred_sarimax",
        "pred_ml_random_forest",
        "pred_ml_hist_gb",
        "pred_ml_svr",
        "pred_dl_lstm",
        "pred_dl_gru",
        "pred_dl_conv1d_bigru",
    ]

    calme_vals = [b04_analysis[k]["RMSE_Calme"] for k in keys]
    turb_vals = [b04_analysis[k]["RMSE_Turbulent"] for k in keys]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width / 2, calme_vals, width, label="Régime Calme (GARCH faible)", color="#1b9e77")
    ax.bar(x + width / 2, turb_vals, width, label="Régime Turbulent (Rupture B04)", color="#d95f02")

    ax.set_title("Expérience B04 : Sensibilité aux ruptures de régime (Modèles Linéaires vs ML vs Deep Learning)", fontsize=12, fontweight="bold")
    ax.set_ylabel("RMSE Hors Échantillon (Validation + Test)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = Path(cfg["paths"]["figure_b04_file"])
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Graphique B04 sauvegardé : {fig_path}")


if __name__ == "__main__":
    main()