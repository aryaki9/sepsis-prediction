#!/usr/bin/env python3
# src/data_preprocessing.py
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

def load_and_concat(input_dir):
    input_dir = Path(input_dir)
    files = list(input_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError('No CSVs in input dir')
    dfs = []
    for f in files:
        df = pd.read_csv(f, parse_dates=['charttime'])
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def add_delta_features(df, feature_cols):
    """Compute first-order differences per patient for specified columns."""
    dfs = []
    for pid, g in df.groupby('patient_id'):
        g = g.sort_index()
        deltas = g[feature_cols].diff().fillna(0.0)
        deltas.columns = [f'{c}_delta' for c in deltas.columns]
        g = pd.concat([g, deltas], axis=1)
        dfs.append(g)
    return pd.concat(dfs)


def preprocess(df, resample_h='1H', add_deltas=False):
    # expect patient_id, charttime, vitals..., sepsis_label
    patients = []
    grouped = df.groupby('patient_id')
    for pid, g in grouped:
        g = g.set_index('charttime').sort_index()
        # resample to hourly, taking mean for numeric columns
        g_hour = g.resample(resample_h).mean()
        # forward/backward fill small gaps
        g_hour = g_hour.ffill().bfill()
        g_hour['patient_id'] = pid
        # preserve sepsis_label if it exists (it will be NaN on aggregated rows)
        if 'sepsis_label' in g.columns:
            # aggregate label as max within hour
            label_hour = g['sepsis_label'].resample(resample_h).max().fillna(0)
            g_hour['sepsis_label'] = label_hour
        patients.append(g_hour)
    resampled = pd.concat(patients)
    if add_deltas:
        feat_cols = [c for c in resampled.columns if c not in ('patient_id', 'sepsis_label') and not c.endswith('_delta')]
        resampled = add_delta_features(resampled, feat_cols)
    return resampled

def make_windows(df, window_size=12, prediction_horizon=6, features=None):
    X_list, y_list, id_list, time_list = [], [], [], []
    grouped = df.groupby('patient_id')
    for pid, g in grouped:
        g = g.sort_index()
        if features is None:
            features = [c for c in g.columns if c not in ('patient_id', 'sepsis_label')]
        arr = g[features].values
        labels = g['sepsis_label'].fillna(0).astype(int).values if 'sepsis_label' in g.columns else np.zeros(len(g), dtype=int)
        T = len(g)
        for t in range(window_size - 1, T - prediction_horizon):
            x = arr[t - window_size + 1:t + 1]
            y = int(labels[t + 1: t + 1 + prediction_horizon].any())
            X_list.append(x)
            y_list.append(y)
            id_list.append(pid)
            time_list.append(g.index[t])
    if len(X_list)==0:
        raise ValueError('No windows generated. Check window/horizon or data length.')
    X = np.stack(X_list)
    y = np.array(y_list)
    return X, y, np.array(id_list), np.array(time_list), features

def save_processed(X, y, ids, times, features, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'X.npy', X)
    np.save(out_dir / 'y.npy', y)
    joblib.dump(ids.tolist(), out_dir / 'ids.pkl')
    joblib.dump([str(t) for t in times.tolist()], out_dir / 'times.pkl')
    joblib.dump(features, out_dir / 'features.pkl')

def fit_scaler(X, out_dir):
    N, W, F = X.shape
    flat = X.reshape(-1, F)
    scaler = StandardScaler()
    scaler.fit(flat)
    joblib.dump(scaler, Path(out_dir) / 'scaler.pkl')
    Xs = scaler.transform(flat).reshape(N, W, F)
    np.save(Path(out_dir) / 'X_scaled.npy', Xs)
    return scaler

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--window', type=int, default=12)
    p.add_argument('--horizon', type=int, default=6)
    p.add_argument('--add-deltas', action='store_true', help='Append per-feature temporal deltas to each window')
    args = p.parse_args()

    print('Loading CSVs from', args.input)
    raw = load_and_concat(args.input)
    print('Preprocessing...')
    proc = preprocess(raw, add_deltas=args.add_deltas)
    print('Windowing...')
    X, y, ids, times, features = make_windows(proc, window_size=args.window, prediction_horizon=args.horizon)
    print(f'Generated {len(X)} windows with {len(features)} features.')
    print('Saving processed...')
    save_processed(X, y, ids, times, features, args.out)
    print('Fitting scaler and saving scaled arrays...')
    fit_scaler(X, args.out)
    print('Saved processed data to', args.out)
