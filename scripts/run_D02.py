import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Permet d'exécuter ce script depuis la racine du projet : python scripts/audit_data.py
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data import (
    download_and_snapshot,
    load_config,
    prepare_and_freeze_dataset,
    run_quality_audit,
)


def main():
    config = load_config("configs/data_config.yaml")

    print("1. Téléchargement des données XLE & SPY et création du snapshot...")
    raw_df, metadata = download_and_snapshot(config, save_raw=True)

    print("2. Exécution de l'audit qualité...")
    audit_report = run_quality_audit(raw_df, ["XLE", "SPY"])
    print(json.dumps(audit_report, indent=2))

    print("\n3. Nettoyage, calcul des rendements et gel du dataset...")
    df = prepare_and_freeze_dataset(raw_df, metadata, config)
    print("Répartition des séances par split :")
    print(df["split"].value_counts())

    print("\n4. Génération du graphique de cohérence...")
    fig_dir = Path("reports/D02_data_audit")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Sauvegarde structurée des résultats de l'audit dans un fichier JSON
    resultat_d02 = {
        "audit_qualite": audit_report,
        "repartition_splits": df["split"].value_counts().to_dict(),
        "metadonnees_acquisition": metadata,
    }
    report_file = fig_dir / "resultat_livrable_02.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(resultat_d02, f, indent=4, ensure_ascii=False)
    print(f"Rapport d'audit sauvegardé : {report_file}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]})

    xle_norm = 100 * df["XLE_Close"] / df["XLE_Close"].iloc[0]
    spy_norm = 100 * df["SPY_Close"] / df["SPY_Close"].iloc[0]

    ax1.plot(df.index, xle_norm, label="XLE (Énergie US - Base 100)", color="#d95f02", linewidth=1.5)
    ax1.plot(df.index, spy_norm, label="SPY (S&P 500 - Base 100)", color="#1f78b4", linewidth=1.5, alpha=0.85)

    ax1.axvspan(pd.to_datetime("2018-01-01"), pd.to_datetime("2022-12-31"), color="green", alpha=0.06, label="Train (2018-2022)")
    ax1.axvspan(pd.to_datetime("2023-01-01"), pd.to_datetime("2024-12-31"), color="orange", alpha=0.08, label="Validation (2023-2024)")
    ax1.axvspan(pd.to_datetime("2025-01-01"), df.index.max(), color="purple", alpha=0.08, label="Test (2025-2026)")

    ax1.set_title("Audit de cohérence : Évolution comparée XLE vs SPY (Base 100)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Indice Base 100")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(df.index, df["XLE_ret_log"] * 100, color="#7570b3", linewidth=0.8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("Rendements logarithmiques journaliers de XLE (%) — Clusters de volatilité", fontsize=11)
    ax2.set_ylabel("Rendement (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    output_img = fig_dir / "d02_coherence_xle_spy.png"
    plt.savefig(output_img, dpi=150)
    plt.close()
    print(f"Graphique sauvegardé : {output_img}")


if __name__ == "__main__":
    main()