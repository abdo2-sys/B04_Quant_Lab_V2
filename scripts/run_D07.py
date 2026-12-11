import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.streamlit_app import load_default_pipeline_outputs
from src.strategy import get_latest_trading_action


def main():
    out_dir = Path("reports/D07_app")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_data, merged, feat_imp = load_default_pipeline_outputs()
    last_row = merged.iloc[-1]
    last_close = float(df_data["XLE_Close"].reindex(merged.index).iloc[-1])

    sample_rec = get_latest_trading_action(
        pred_return=float(last_row["pred_ml_random_forest"]),
        max_allowed_weight=float(last_row["max_allowed_weight"]),
        volatility_regime=str(last_row["volatility_regime"]),
        last_close=last_close,
    )

    rapport_d07 = {
        "statut_application": "OK - Prête pour démonstration Streamlit",
        "nombre_ecrans": 4,
        "ecrans": [
            "1. Recommandation du Jour (Today's Order)",
            "2. Mon Portefeuille & Performance (My Wallet)",
            "3. Simulateur de Stratégie (Strategy Simulator)",
            "4. Alertes & Explorateur de Risque (Risk & Alerts)",
        ],
        "support_csv_utilisateur": True,
        "exemple_carte_decision_jour": sample_rec,
    }

    report_path = out_dir / "resultat_livrable_07.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rapport_d07, f, indent=4, ensure_ascii=False)
    print(f"Rapport D07 sauvegardé : {report_path}")


if __name__ == "__main__":
    main()