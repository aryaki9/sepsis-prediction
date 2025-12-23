#!/usr/bin/env python3
# src/evaluate.py
import argparse
import torch
from src.utils import load_numpy, compute_auc
from src.models import LSTMClassifier, GRUClassifier, AttentiveRNNClassifier
import numpy as np
import matplotlib.pyplot as plt

def build_model(kind, input_size):
    if kind == 'gru':
        return GRUClassifier(input_size=input_size)
    if kind == 'attn':
        return AttentiveRNNClassifier(input_size=input_size)
    return LSTMClassifier(input_size=input_size)


def mc_dropout_predict(model, x, n_samples=20, device='cpu'):
    model.train()  # keep dropout active
    outs = []
    for _ in range(n_samples):
        with torch.no_grad():
            logits = model(x.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
        outs.append(probs)
    outs = np.stack(outs, 0)
    return outs.mean(0), outs.std(0)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--model', choices=['lstm', 'gru', 'attn'], default='lstm')
    p.add_argument('--mc-samples', type=int, default=30)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    X, y, ids, times, features = load_numpy(args.data)
    model = build_model(args.model, input_size=X.shape[2])
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    model = model.to(args.device)
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(args.device)
    probs, stds = mc_dropout_predict(model, X_t, n_samples=args.mc_samples, device=args.device)
    roc, pr = compute_auc(y, probs)
    print('ROC', roc, 'PR', pr, 'Uncertainty mean', stds.mean())
    # calibration plot
    bins = np.linspace(0, 1, 11)
    inds = np.digitize(probs, bins) - 1
    acc = [y[inds == i].mean() if np.any(inds == i) else np.nan for i in range(len(bins))]
    plt.plot(bins, acc, marker='o')
    plt.xlabel('Predicted prob bin')
    plt.ylabel('Empirical freq')
    plt.title('Calibration')
    plt.show()
