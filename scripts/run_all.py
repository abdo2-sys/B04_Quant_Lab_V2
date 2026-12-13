import subprocess
import sys
from pathlib import Path

PIPELINE_STEPS = [
    ("Livrable D02 — Audit & Préparation des données", ["python", "scripts/run_D02.py"]),
    ("Livrable D03 — Modèles Économétriques (ARIMA / SARIMAX)", ["python", "scripts/run_D03.py"]),
    ("Livrable D04 — Modélisation du Risque & Régimes GARCH(1,1)", ["python", "scripts/run_D04.py"]),
    ("Livrable D05 — Benchmark Machine Learning & Deep Learning", ["python", "scripts/run_D05.py"]),
    ("Livrable D06 — Stratégie de Trading & Backtest Net", ["python", "scripts/run_D06.py"]),
    ("Livrable D07 — Validation Application Streamlit", ["python", "scripts/run_D07.py"]),
    ("Livrable D08 — Génération du Rapport Final", ["python", "scripts/run_D08.py"]),
    ("Tests Automatisés — Vérification Zéro Leakage (Pytest)", ["pytest", "-v"]),
]


def main():
    root = Path(__file__).resolve().parent.parent
    print("=== DÉMARRAGE DU PIPELINE COMPLET B04 (D02 -> D08) ===\n")

    for label, cmd in PIPELINE_STEPS:
        print(f"---> Exécution : {label}")
        result = subprocess.run(cmd, cwd=root)
        if result.returncode != 0:
            print(f"\n[ERREUR] Échec à l'étape : {label}")
            sys.exit(result.returncode)
        print(f"[OK] {label} terminé avec succès.\n")

    print("=== PIPELINE COMPLET VALIDÉ À 100 % ===")
    print("Pour lancer l'application web : streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()