import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.svm import SVR
from torch.utils.data import DataLoader, TensorDataset


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# ARCHITECTURES DEEP LEARNING (3 MODÈLES SÉQUENTIELS PYTORCH)
# ==============================================================================
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class GRUForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class Conv1DBiGRUForecaster(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bigru = nn.GRU(32, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        # x: (batch, seq_len, features) -> Conv1d attend (batch, features, seq_len)
        x_c = self.relu(self.conv1d(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.bigru(x_c)
        return self.fc(out[:, -1, :]).squeeze(-1)


def create_sequences(
    X: np.ndarray, y: np.ndarray, splits: np.ndarray, dates: pd.Index, lookback: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
    """Construit des séquences glissantes de longueur `lookback` strictement causales."""
    X_seq, y_seq, s_seq, d_seq = [], [], [], []
    for i in range(lookback - 1, len(X)):
        X_seq.append(X[i - lookback + 1 : i + 1])
        y_seq.append(y[i])
        s_seq.append(splits[i])
        d_seq.append(dates[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(s_seq), pd.Index(d_seq)


def train_and_predict_dl_model(
    model: nn.Module,
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    s_seq: np.ndarray,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
) -> np.ndarray:
    """Entraîne un modèle PyTorch uniquement sur le Train avec Early Stopping sur Validation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    train_idx = s_seq == "train"
    val_idx = s_seq == "val"

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_seq[train_idx]), torch.tensor(y_seq[train_idx])),
        batch_size=batch_size,
        shuffle=True,
    )

    X_val_t = torch.tensor(X_seq[val_idx]).to(device)
    y_val_t = torch.tensor(y_seq[val_idx]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.HuberLoss(delta=0.02)

    best_val_loss = float("inf")
    best_weights = None
    no_improve = 0

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    with torch.no_grad():
        all_preds = model(torch.tensor(X_seq).to(device)).cpu().numpy()

    return all_preds


# ==============================================================================
# PIPELINE COMPLET : 3 MODÈLES ML + 3 MODÈLES DL + EXPLICABILITÉ
# ==============================================================================
def run_ml_and_dl_suite(
    scaled_df: pd.DataFrame, feature_cols: List[str], cfg: dict
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Entraîne les 3 modèles ML (RandomForest, HistGradientBoosting, SVR) et les
    3 modèles DL (LSTM, GRU, Conv1D_BiGRU) uniquement sur Train, et génère les
    prévisions alignées sur l'ensemble de la période + l'importance des variables.
    """
    set_global_seed(cfg["ml_dl"]["seed"])

    X_all = scaled_df[feature_cols].values
    y_all = scaled_df["target_next_ret"].values
    s_all = scaled_df["split"].values
    train_mask = s_all == "train"

    X_train, y_train = X_all[train_mask], y_all[train_mask]

    preds_df = pd.DataFrame(index=scaled_df.index)
    preds_df["split"] = s_all
    preds_df["actual_next_ret"] = y_all

    # --- 1. LES 3 MODÈLES MACHINE LEARNING ---
    rf_cfg = cfg["ml_dl"]["ml_models"]["random_forest"]
    hgb_cfg = cfg["ml_dl"]["ml_models"]["hist_gradient_boosting"]
    svr_cfg = cfg["ml_dl"]["ml_models"]["svr"]

    ml_models = {
        "pred_ml_random_forest": RandomForestRegressor(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            random_state=cfg["ml_dl"]["seed"],
            n_jobs=-1,
        ),
        "pred_ml_hist_gb": HistGradientBoostingRegressor(
            max_iter=hgb_cfg["max_iter"],
            max_depth=hgb_cfg["max_depth"],
            learning_rate=hgb_cfg["learning_rate"],
            l2_regularization=hgb_cfg["l2_regularization"],
            random_state=cfg["ml_dl"]["seed"],
        ),
        "pred_ml_svr": SVR(
            C=svr_cfg["C"],
            epsilon=svr_cfg["epsilon"],
            kernel=svr_cfg["kernel"],
        ),
    }

    feature_importance = {}
    for col_name, model in ml_models.items():
        model.fit(X_train, y_train)
        preds_df[col_name] = model.predict(X_all)

        if col_name == "pred_ml_random_forest":
            importances = model.feature_importances_
            feature_importance = {
                feat: round(float(imp * 100), 2)
                for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
            }

    # --- 2. LES 3 MODÈLES DEEP LEARNING ---
    lookback = cfg["ml_dl"]["lookback_window"]
    X_seq, y_seq, s_seq, d_seq = create_sequences(X_all, y_all, s_all, scaled_df.index, lookback)
    n_features = len(feature_cols)

    dl_models = {
        "pred_dl_lstm": LSTMForecaster(input_dim=n_features),
        "pred_dl_gru": GRUForecaster(input_dim=n_features),
        "pred_dl_conv1d_bigru": Conv1DBiGRUForecaster(input_dim=n_features),
    }

    for col_name, net in dl_models.items():
        seq_preds = train_and_predict_dl_model(
            model=net,
            X_seq=X_seq,
            y_seq=y_seq,
            s_seq=s_seq,
            epochs=cfg["ml_dl"]["epochs"],
            batch_size=cfg["ml_dl"]["batch_size"],
            lr=cfg["ml_dl"]["learning_rate"],
            weight_decay=cfg["ml_dl"]["weight_decay"],
            patience=cfg["ml_dl"]["early_stopping_patience"],
        )
        preds_df.loc[d_seq, col_name] = seq_preds

    return preds_df.dropna(), feature_importance


def evaluate_ml_dl_and_b04_regimes(
    merged_preds: pd.DataFrame, model_cols: List[str]
) -> Tuple[dict, dict]:
    """
    1. Calcule les métriques standards (RMSE, MAE, Direction) par split (train, val, test).
    2. Répond à la question scientifique B04 : compare la dégradation relative entre
       régime Calme et régime Turbulent pour les modèles linéaires (D03) vs non-linéaires (D05).
    """
    metrics_by_split = {}
    for split_name in ["train", "val", "test"]:
        sub = merged_preds[merged_preds["split"] == split_name].dropna()
        if sub.empty:
            continue
        y_true = sub["actual_next_ret"].values
        metrics_by_split[split_name] = {}

        for m_col in model_cols:
            if m_col not in sub.columns:
                continue
            y_pred = sub[m_col].values
            rmse = float(root_mean_squared_error(y_true, y_pred))
            mae = float(mean_absolute_error(y_true, y_pred))
            dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100)
            metrics_by_split[split_name][m_col] = {
                "RMSE": round(rmse, 6),
                "MAE": round(mae, 6),
                "Directional_Accuracy_Pct": round(dir_acc, 2),
            }

    # Analyse B04 hors échantillon (Validation + Test) selon le régime GARCH du D04
    oos = merged_preds[merged_preds["split"].isin(["val", "test"])].dropna()
    b04_regime_analysis = {}
    if "volatility_regime" in oos.columns:
        calme_df = oos[oos["volatility_regime"] == "Calme"]
        turb_df = oos[oos["volatility_regime"] == "Turbulent"]

        for m_col in model_cols:
            if m_col not in oos.columns:
                continue
            rmse_calme = float(root_mean_squared_error(calme_df["actual_next_ret"], calme_df[m_col]))
            rmse_turb = float(root_mean_squared_error(turb_df["actual_next_ret"], turb_df[m_col]))
            degradation_pct = ((rmse_turb - rmse_calme) / rmse_calme) * 100.0
            b04_regime_analysis[m_col] = {
                "RMSE_Calme": round(rmse_calme, 6),
                "RMSE_Turbulent": round(rmse_turb, 6),
                "Degradation_RMSE_Pct": round(float(degradation_pct), 2),
            }

    return metrics_by_split, b04_regime_analysis