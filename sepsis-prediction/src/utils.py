# src/utils.py
import numpy as np
import torch
import joblib
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from pathlib import Path

def load_numpy(out_dir):
    p = Path(out_dir)
    X = np.load(p / 'X_scaled.npy')
    y = np.load(p / 'y.npy')
    ids = joblib.load(p / 'ids.pkl')
    times = joblib.load(p / 'times.pkl')
    features = joblib.load(p / 'features.pkl')
    return X, y, ids, times, features

def to_torch(X, y, device='cpu'):
    X = torch.tensor(X, dtype=torch.float32).to(device)
    y = torch.tensor(y, dtype=torch.float32).to(device)
    return X, y

def compute_auc(y_true, y_score):
    roc = roc_auc_score(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    pr = auc(rec, prec)
    return roc, pr

def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
