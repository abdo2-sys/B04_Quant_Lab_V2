# XLE Trading Assistant : Investir sans Stress (Projet Quantitatif B04)

**Auteurs :** Ilyas Bounouala & Abderrahmane Aitmansour  
**Actif étudié :** XLE (Energy Select Sector SPDR Fund) — Benchmark : SPY  
**Question de recherche (B04) :** *Les changements brusques de dynamique (régimes turbulents) dégradent-ils plus sévèrement les modèles linéaires que les modèles non-linéaires ?*

---

## 1. Architecture du Dépôt

```text
B04_Quant_Lab_V2/
├── app/
│   └── streamlit_app.py        # Application web interactive (4 écrans + live yfinance)
├── configs/
│   └── data_config.yaml        # Paramètres figés, splits temporels et hyperparamètres
├── data/
│   ├── raw/                    # Données brutes téléchargées
│   └── processed/              # Jeux de données nettoyés et prédictions (Parquet)
├── reports/                    # Rapports JSON et graphiques générés (D01 à D08)
├── scripts/
│   ├── run_D02.py ... run_D08.py
│   └── run_all.py              # Exécution reproductible complète en 1 commande
├── src/
│   ├── data.py                 # Audit et chargement causal sans fuite temporelle
│   ├── features.py             # 19 variables techniques, macro (SPY) et risque
│   ├── risk.py                 # Test ARCH-LM, GARCH(1,1) récursif, VaR/ES et régimes
│   ├── strategy.py             # Allocation dynamique GARCH, frais (10 bps) et décisions
│   └── models/
│       ├── econometrics.py     # ARIMA & SARIMAX automatiques
│       └── ml_dl.py            # RandomForest, HistGB, SVR, LSTM, GRU, Conv1D-BiGRU
├── tests/                      # Suite de tests unitaires et anti-leakage (pytest)
└── requirements.txt