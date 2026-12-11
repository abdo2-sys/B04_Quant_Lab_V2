import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import load_frozen_data
from src.risk import compute_garch_risk_metrics, evaluate_risk_backtest, load_risk_config


def main():
    risk_cfg = load_risk_config("configs/risk_config.yaml")
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    df_preds = pd.read_parquet("data/processed/d03_predictions.parquet")

    out_dir = Path(risk_cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Exécution du test ARCH-LM et estimation du modèle GARCH(1,1)...")
    risk_df, diagnostics = compute_garch_risk_metrics(
        df_data=df_data,
        df_preds=df_preds,
        residual_col=risk_cfg["risk"]["residual_column"],
        target_daily_vol=risk_cfg["risk"]["target_daily_vol"],
        regime_quantile=risk_cfg["risk"]["regime_quantile"],
        capital_initial=risk_cfg["risk"]["capital_initial"],
    )

    print("2. Backtest hors échantillon de la VaR, de l'Expected Shortfall et des régimes B04...")
    backtest_metrics = evaluate_risk_backtest(risk_df)

    # Sauvegarde des séries de risque pour le Livrable D06 (Stratégie) et Streamlit
    risk_out_path = Path(risk_cfg["paths"]["risk_output_file"])
    risk_out_path.parent.mkdir(parents=True, exist_ok=True)
    risk_df.to_parquet(risk_out_path)

    # Sauvegarde du rapport JSON structuré D04
    rapport_d04 = {
        "diagnostics_garch": diagnostics,
        "backtest_risque_par_split": backtest_metrics,
        "interpretation": (
            "Effet ARCH statistiquement confirmé sur les résidus : la volatilité est persistante "
            "et le dimensionnement dynamique réduit automatiquement l'exposition en régime turbulent."
            if diagnostics["arch_lm_test_train"]["arch_effect_detected_5pct"]
            else "Pas d'effet ARCH significatif détecté à 5 %."
        ),
    }

    report_path = Path(risk_cfg["paths"]["report_json"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rapport_d04, f, indent=4, ensure_ascii=False)
    print(f"Rapport D04 sauvegardé : {report_path}")

    # Génération du graphique Volatilité GARCH, VaR 95% et Exposition dynamique (Validation + Test)
    oos = risk_df[risk_df["split"].isin(["val", "test"])].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(oos.index, oos["actual_next_ret"] * 100, label="Rendement Réel XLE (%)", color="gray", alpha=0.5, linewidth=0.9)
    ax1.plot(oos.index, -oos["var_95_pct"] * 100, label="VaR 95% GARCH (-%)", color="#d95f02", linewidth=1.3)
    ax1.plot(oos.index, -oos["es_95_pct"] * 100, label="Expected Shortfall 95% (-%)", color="#7570b3", linestyle="--", linewidth=1.2)
    ax1.axvline(pd.to_datetime("2025-01-01"), color="black", linestyle=":", linewidth=1.2, label="Début Test (2025)")
    ax1.set_title("Livrable D04 : Rendements réels vs VaR 95 % et Expected Shortfall GARCH(1,1)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Rendement / Perte (%)")
    ax1.legend(loc="lower left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.fill_between(oos.index, 0, oos["max_allowed_weight"] * 100, color="#1b9e77", alpha=0.4, label="Exposition Max Autorisée (%)")
    ax2.plot(oos.index, oos["max_allowed_weight"] * 100, color="#1b9e77", linewidth=1.2)
    ax2.set_title("Dimensionnement dynamique du risque (Position Sizing piloté par GARCH)", fontsize=11)
    ax2.set_ylabel("Poids Max (%)")
    ax2.set_xlabel("Date")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = Path(risk_cfg["paths"]["figure_file"])
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Figure D04 sauvegardée : {fig_path}")


if __name__ == "__main__":
    main()