# 📊 Dictionnaire des Données & Traçabilité (Livrable D02)

## 1. Provenance et Acquisition
* **Source :** Yahoo Finance (`yfinance`)
* **Actif principal :** `XLE` (*Energy Select Sector SPDR Fund*)
* **Benchmark :** `SPY` (*SPDR S&P 500 ETF Trust*)
* **Fréquence :** Journalière (`1d` — jours ouvrés NYSE/Arca du lundi au vendredi, week-ends et jours fériés exclus)
* **Fuseau horaire :** `America/New_York` (index normalisé sur la date de séance)
* **Convention d'ajustement :** `auto_adjust = True` (prix OHLC ajustés des dividendes et splits).
* **Reproductibilité :** Snapshot brut horodaté archivé dans `data/raw/` et jeu de données gelé stocké dans `data/processed/xle_spy_frozen.parquet` (accompagné de `xle_spy_metadata.json`).

## 2. Dictionnaire des Variables (`xle_spy_frozen.parquet`)

Toutes les variables de la ligne $t$ sont observables **après la clôture de la séance $t$**.

| Nom de la colonne | Type | Unité | Description |
| :--- | :--- | :--- | :--- |
| `XLE_Open` | `float64` | USD | Prix d'ouverture ajusté de XLE à la séance $t$. |
| `XLE_High` | `float64` | USD | Prix le plus haut ajusté de XLE durant la séance $t$. |
| `XLE_Low` | `float64` | USD | Prix le plus bas ajusté de XLE durant la séance $t$. |
| `XLE_Close` | `float64` | USD | Prix de clôture ajusté de XLE à la séance $t$. |
| `XLE_Volume` | `int64` | Actions | Volume total d'actions XLE échangées durant la séance $t$. |
| `SPY_Open` | `float64` | USD | Prix d'ouverture ajusté de SPY à la séance $t$. |
| `SPY_High` | `float64` | USD | Prix le plus haut ajusté de SPY durant la séance $t$. |
| `SPY_Low` | `float64` | USD | Prix le plus bas ajusté de SPY durant la séance $t$. |
| `SPY_Close` | `float64` | USD | Prix de clôture ajusté de SPY à la séance $t$. |
| `SPY_Volume` | `int64` | Actions | Volume total d'actions SPY échangées durant la séance $t$. |
| `XLE_ret_simple` | `float64` | Ratio | Rendement arithmétique journalier : $(P_t - P_{t-1}) / P_{t-1}$. |
| `XLE_ret_log` | `float64` | Log-ratio | Rendement logarithmique journalier : $\ln(P_t / P_{t-1})$. |
| `SPY_ret_simple` | `float64` | Ratio | Rendement arithmétique journalier de SPY. |
| `SPY_ret_log` | `float64` | Log-ratio | Rendement logarithmique journalier de SPY. |
| `split` | `string` | Catégorie | Partition temporelle : `train` (2018–2022), `val` (2023–2024), `test` (2025–30/10/2026). |

## 3. Contrôles Qualité
* **Synchronisation :** Intersection stricte des séances cotées entre `XLE` et `SPY`.
* **Intégrité OHLC :** Vérification que $High_t \ge Low_t$, $Prix_t > 0$ et $Volume_t > 0$.
* **Ruptures de régime :** Les chocs extrêmes du secteur énergétique (ex. crise pétrolière de 2020) sont conservés car ils constituent le cœur de la problématique **B04**.