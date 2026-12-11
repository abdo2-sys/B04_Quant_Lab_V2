import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import load_frozen_data
from src.strategy import (
    compute_strategy_metrics,
    get_latest_trading_action,
    load_strategy_config,
    run_strategy_backtest,
)


def main():
    cfg = load_strategy_config("configs/strategy_config.yaml")
    strat_cfg = cfg["strategy"]

    out_dir = Path(cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Fusion des prévisions D03, du risque GARCH D04 et des prévisions ML/DL D05...")
    df_data, _ = load_frozen_data("configs/data_config.yaml")
    df_d03 = pd.read_parquet("data/processed/d03_predictions.parquet")
    df_d04 = pd.read_parquet("data/processed/d04_risk.parquet")
    df_d05 = pd.read_parquet("data/processed/d05_predictions.parquet")

    merged = df_d05.join(df_d03[["pred_arima", "pred_sarimax"]], how="inner")
    merged = merged.join(df_d04[["max_allowed_weight", "volatility_regime", "garch_vol_next"]], how="inner")

    candidate_models = {
        "SARIMAX (Économétrie D03)": "pred_sarimax",
        "RandomForest (ML D05)": "pred_ml_random_forest",
        "HistGradientBoosting (ML D05)": "pred_ml_hist_gb",
        "LSTM (Deep Learning D05)": "pred_dl_lstm",
        "GRU (Deep Learning D05)": "pred_dl_gru",
    }

    print("2. Simulation des stratégies avec coûts de transaction et gestion du risque GARCH...")
    all_metrics = {}
    backtests = {}

    for label, col in candidate_models.items():
        bt = run_strategy_backtest(
            df_merged=merged,
            pred_col=col,
            initial_capital=strat_cfg["initial_capital"],
            transaction_cost_bps=strat_cfg["transaction_cost_bps"],
            signal_threshold_mult=strat_cfg["signal_threshold_mult"],
            allow_short=strat_cfg["allow_short"],
            use_garch_sizing=strat_cfg["use_garch_sizing"],
        )
        backtests[label] = bt
        all_metrics[label] = {
            "validation": compute_strategy_metrics(bt[bt["split"] == "val"], strat_cfg["initial_capital"]),
            "test": compute_strategy_metrics(bt[bt["split"] == "test"], strat_cfg["initial_capital"]),
        }

    # Sélection de la meilleure stratégie sur le Sharpe Ratio net en Validation
    best_strat_label = max(
        candidate_models.keys(),
        key=lambda k: all_metrics[k]["validation"]["Sharpe_Ratio_Net"],
    )
    best_bt = backtests[best_strat_label]

    # Sauvegarde du backtest gagnant pour Streamlit
    bt_out_path = Path(cfg["paths"]["backtest_output_file"])
    bt_out_path.parent.mkdir(parents=True, exist_ok=True)
    best_bt.to_parquet(bt_out_path)

    # Simulation de la recommandation du jour pour le client (dernière séance)
    last_row = merged.iloc[-1]
    last_close = float(df_data["XLE_Close"].reindex(merged.index).iloc[-1])
    best_col = candidate_models[best_strat_label]

    recommandation_jour = get_latest_trading_action(
        pred_return=float(last_row[best_col]),
        max_allowed_weight=float(last_row["max_allowed_weight"]),
        volatility_regime=str(last_row["volatility_regime"]),
        last_close=last_close,
        capital=strat_cfg["initial_capital"],
        transaction_cost_bps=strat_cfg["transaction_cost_bps"],
        signal_threshold_mult=strat_cfg["signal_threshold_mult"],
        allow_short=strat_cfg["allow_short"],
    )

    rapport_d06 = {
        "parametres_strategie": strat_cfg,
        "meilleure_strategie_validation": best_strat_label,
        "recommandation_client_derniere_seance": recommandation_jour,
        "performances_comparatives_par_strategie": all_metrics,
    }

    report_path = Path(cfg["paths"]["report_json"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rapport_d06, f, indent=4, ensure_ascii=False)
    print(f"Rapport D06 sauvegardé : {report_path}")

    # Graphique : Courbe de capital (Brute vs Nette vs Buy & Hold) et Drawdown sur Validation + Test
    oos = best_bt[best_bt["split"].isin(["val", "test"])].copy()
    scale_factor = strat_cfg["initial_capital"] / oos["equity_net"].iloc[0]
    eq_net_oos = oos["equity_net"] * scale_factor
    eq_gross_oos = oos["equity_gross"] * (strat_cfg["initial_capital"] / oos["equity_gross"].iloc[0])
    eq_bh_oos = oos["equity_buy_hold"] * (strat_cfg["initial_capital"] / oos["equity_buy_hold"].iloc[0])

    dd_net_oos = (eq_net_oos / eq_net_oos.cummax()) - 1.0
    dd_bh_oos = (eq_bh_oos / eq_bh_oos.cummax()) - 1.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(oos.index, eq_net_oos, label=f"Stratégie Nette ({best_strat_label})", color="#1b9e77", linewidth=1.8)
    ax1.plot(oos.index, eq_gross_oos, label="Stratégie Brute (sans frais)", color="#1b9e77", linestyle="--", alpha=0.6)
    ax1.plot(oos.index, eq_bh_oos, label="Benchmark Buy & Hold (XLE)", color="#7570b3", linewidth=1.4)
    ax1.axvline(pd.to_datetime("2025-01-01"), color="black", linestyle=":", linewidth=1.2, label="Début Test (2025)")
    ax1.set_title("Livrable D06 : Évolution du portefeuille (100 000 $) — Validation & Test", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Valeur du Portefeuille (USD)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.fill_between(oos.index, dd_bh_oos * 100, 0, color="#7570b3", alpha=0.25, label="Drawdown Buy & Hold (%)")
    ax2.plot(oos.index, dd_net_oos * 100, color="#d95f02", linewidth=1.3, label="Drawdown Stratégie Nette (%)")
    ax2.set_title("Comparaison des pertes maximales (Drawdown)", fontsize=11)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path = Path(cfg["paths"]["figure_equity_file"])
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Graphique D06 sauvegardé : {fig_path}")


if __name__ == "__main__":
    main()