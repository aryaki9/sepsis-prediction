#!/usr/bin/env python3
# src/train.py
import argparse
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from src.utils import load_numpy, to_torch, compute_auc, save_model
from src.models import LSTMClassifier, GRUClassifier, AttentiveRNNClassifier
import numpy as np
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_type, input_size, hidden_size, num_layers, dropout):
    if model_type == 'gru':
        return GRUClassifier(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    if model_type == 'attn':
        return AttentiveRNNClassifier(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)
    return LSTMClassifier(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout)


def train_loop(
    model,
    opt,
    sched,
    loss_fn,
    train_dl,
    val_dl,
    device,
    n_epochs=20,
    ckpt_path='saved_models/best.pt',
    patience=5,
    grad_clip=1.0,
):
    best_auc = 0.0
    epochs_no_improve = 0
    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            total_loss += loss.item()
        if sched:
            sched.step()
        avg_loss = total_loss / len(train_dl)
        # val
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.sigmoid(logits).cpu().numpy()
                ps.append(probs)
                ys.append(yb.numpy())
        ys = np.concatenate(ys)
        ps = np.concatenate(ps)
        roc, pr = compute_auc(ys, ps)
        print(f'Epoch {epoch} Loss {avg_loss:.4f} ROC {roc:.4f} PR {pr:.4f}')
        if roc > best_auc:
            best_auc = roc
            epochs_no_improve = 0
            save_model(model, ckpt_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'Early stopping at epoch {epoch} (no AUC improvement for {patience} epochs).')
                break
    print('Training done. Best ROC:', best_auc)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--device', default='cpu')
    p.add_argument('--model', choices=['lstm', 'gru', 'attn'], default='lstm')
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--scheduler-gamma', type=float, default=0.95)
    p.add_argument('--val-split', type=float, default=0.2)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--pos-weight', type=float, default=None, help='Override auto-computed pos_weight for BCEWithLogitsLoss')
    p.add_argument('--ckpt', type=str, default='saved_models/best.pt', help='Checkpoint path to save best model')
    args = p.parse_args()

    set_seed(args.seed)
    X, y, ids, times, features = load_numpy(args.data)
    N = len(y)
    split = int(N * (1 - args.val_split))
    # shuffle before split to avoid time-order leakage
    perm = np.random.permutation(N)
    X = X[perm]
    y = y[perm]
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    Xtr_t, ytr_t = to_torch(X_tr, y_tr, device=args.device)
    Xv_t, yv_t = to_torch(X_val, y_val, device=args.device)
    train_ds = TensorDataset(Xtr_t, ytr_t)
    val_ds = TensorDataset(Xv_t, yv_t)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    model = build_model(args.model, input_size=X.shape[2], hidden_size=args.hidden, num_layers=args.layers, dropout=args.dropout)
    model = model.to(args.device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.ExponentialLR(opt, gamma=args.scheduler_gamma) if args.scheduler_gamma < 1.0 else None

    # class imbalance handling
    pos_weight = args.pos_weight
    if pos_weight is None:
        pos = y_tr.sum()
        neg = len(y_tr) - pos
        if pos > 0:
            pos_weight = torch.tensor(neg / pos, dtype=torch.float32, device=args.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_loop(
        model,
        opt,
        sched,
        loss_fn,
        train_dl,
        val_dl,
        args.device,
        n_epochs=args.epochs,
        ckpt_path=args.ckpt,
        patience=args.patience,
        grad_clip=args.grad_clip,
    )
