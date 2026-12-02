"""
D05 - Module de Deep Learning Temporel (PyTorch : LSTM, GRU, 1D-CNN, MLP)
Projet : Trading Intelligent - Variante B01 (QQQ vs SPY)

Pourquoi PyTorch et des architectures temporelles (LSTM / GRU / 1D-CNN) ?
--------------------------------------------------------------------------
Un simple MLP statique (scikit-learn) traite chaque jour t de facon isolee.
Les vraies architectures de Deep Learning pour series temporelles financieres
prennent en entree une sequence glissante de W jours (ex: W = 10 seances) :
  X_seq[t] = [X_{t-W+1}, ..., X_t]  ->  P(r_{t+1} > 0)

Modeles PyTorch implementes sous protocole temporel strict :
  1. PyTorch_LSTM    : Long Short-Term Memory (memoire sequentielle longue)
  2. PyTorch_GRU     : Gated Recurrent Unit (version compacte du LSTM)
  3. PyTorch_CNN_1D  : Convolution temporelle 1D (proche TCN)
  4. PyTorch_MLP     : Perceptron multicouche PyTorch (reference tabulaire)

Protocole sans fuite temporelle :
  - StandardScaler ajuste UNIQUEMENT sur le Train (2018-2022)
  - EarlyStopping base UNIQUEMENT sur la perte de Validation (2023-2024)
  - Evaluation finale aveugle sur Test Gele (2025-2026)
"""

import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─── 1. CREATION DE SEQUENCES TEMPORELLES (ZERO LOOKAHEAD) ───────────────────

def create_sequences(X_scaled, y, window=10):
    """
    Transforme une matrice (N, F) en tenseur (N - window + 1, window, F).
    Pour la date t, la sequence contient [t - window + 1, ..., t],
    et la cible correspondante est y[t] (direction de t+1).
    Aucune donnee future n'entre dans la fenetre.
    """
    X_seq, y_seq = [], []
    for i in range(window - 1, len(X_scaled)):
        X_seq.append(X_scaled[i - window + 1 : i + 1])
        y_seq.append(y[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)


def build_temporal_splits(splits, window=10):
    """
    Construit les sequences pour Train, Val et Test en utilisant le contexte
    immediatement precedent (fin du Train pour les premiers jours de Val,
    fin de Val pour les premiers jours de Test) sans fuite inverse.
    """
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_v,  y_v  = splits["X_val"],   splits["y_val"]
    X_te, y_te = splits["X_test"],  splits["y_test"]

    # Train sequences
    X_tr_seq, y_tr_seq = create_sequences(X_tr, y_tr, window=window)

    # Val sequences : prefixer avec les (window-1) derniers jours du Train
    X_v_cat = np.vstack([X_tr[-(window - 1):], X_v])
    y_v_cat = np.concatenate([y_tr[-(window - 1):], y_v])
    X_v_seq, y_v_seq = create_sequences(X_v_cat, y_v_cat, window=window)

    # Test sequences : prefixer avec les (window-1) derniers jours de Val
    X_te_cat = np.vstack([X_v[-(window - 1):], X_te])
    y_te_cat = np.concatenate([y_v[-(window - 1):], y_te])
    X_te_seq, y_te_seq = create_sequences(X_te_cat, y_te_cat, window=window)

    return {
        "X_tr": X_tr_seq, "y_tr": y_tr_seq,
        "X_v":  X_v_seq,  "y_v":  y_v_seq,
        "X_te": X_te_seq, "y_te": y_te_seq,
    }


# ─── 2. ARCHITECTURES PYTORCH ────────────────────────────────────────────────

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class CNN1DClassifier(nn.Module):
    def __init__(self, input_dim, channels=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(channels, 1)

    def forward(self, x):
        # x: (B, W, F) -> (B, F, W)
        x = x.transpose(1, 2)
        h = self.net(x).squeeze(-1)
        return self.fc(h).squeeze(-1)


class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        # Prend le dernier pas de temps (jour t)
        return self.net(x[:, -1, :]).squeeze(-1)


# ─── 3. ENTRAINEMENT AVEC EARLY STOPPING SUR VALIDATION ──────────────────────

def train_and_eval_torch_model(model, seq_data, model_name, epochs=50, lr=1e-3,
                               weight_decay=1e-3, batch_size=32, patience=8):
    """
    Entraine un modele PyTorch sur Train avec EarlyStopping sur la perte
    de Validation. Evalue ensuite sur Validation et Test Gele.
    """
    set_seed(SEED)
    device = torch.device("cpu")
    model = model.to(device)

    X_tr = torch.tensor(seq_data["X_tr"], dtype=torch.float32)
    y_tr = torch.tensor(seq_data["y_tr"], dtype=torch.float32)
    X_v  = torch.tensor(seq_data["X_v"],  dtype=torch.float32)
    y_v  = torch.tensor(seq_data["y_v"],  dtype=torch.float32)
    X_te = torch.tensor(seq_data["X_te"], dtype=torch.float32)
    y_te = seq_data["y_te"]

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_v)
            val_loss = criterion(val_logits, y_v).item()

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    fit_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    def eval_split(X_tensor, y_true):
        model.eval()
        t_inf = time.time()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_tensor)).numpy()
        pred_ms = (time.time() - t_inf) / len(y_true) * 1000.0
        preds = (probs >= 0.5).astype(int)
        return {
            "Modele": model_name,
            "Famille": "Deep Learning (PyTorch)",
            "Accuracy_%": accuracy_score(y_true, preds) * 100.0,
            "Hit_Ratio_%": accuracy_score(y_true, preds) * 100.0,
            "Precision_%": precision_score(y_true, preds, zero_division=0) * 100.0,
            "Recall_%": recall_score(y_true, preds, zero_division=0) * 100.0,
            "Macro_F1_%": f1_score(y_true, preds, average="macro") * 100.0,
            "ROC_AUC_%": roc_auc_score(y_true, probs) * 100.0,
            "Fit_Time_s": fit_time,
            "Pred_Time_ms": pred_ms,
            "y_pred": preds,
            "y_prob": probs,
        }

    res_val  = eval_split(X_v, seq_data["y_v"])
    res_test = eval_split(X_te, y_te)
    return res_val, res_test, model


def run_dl_benchmark(splits, window=10):
    """Execute le benchmark complet des modeles Deep Learning PyTorch."""
    seq_data = build_temporal_splits(splits, window=window)
    n_features = splits["X_train"].shape[1]

    dl_specs = [
        ("PyTorch_LSTM",   LSTMClassifier(n_features, hidden_dim=32, num_layers=2, dropout=0.3)),
        ("PyTorch_GRU",    GRUClassifier(n_features, hidden_dim=32, num_layers=2, dropout=0.3)),
        ("PyTorch_CNN_1D", CNN1DClassifier(n_features, channels=32, dropout=0.3)),
        ("PyTorch_MLP",    PyTorchMLP(n_features, hidden_dim=32, dropout=0.3)),
    ]

    val_results, test_results, cache = [], [], {}
    for name, net in dl_specs:
        rv, rt, trained_net = train_and_eval_torch_model(net, seq_data, name)
        val_results.append(rv)
        test_results.append(rt)
        cache[name] = {"val": rv, "test": rt, "model": trained_net}

    return val_results, test_results, cache
