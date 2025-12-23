# src/features.py
# Feature engineering utilities

import numpy as np
import pandas as pd

def add_time_features(df):
    df = df.copy()
    if 'charttime' in df.columns:
        df['hour_of_day'] = df['charttime'].dt.hour
        df['day_of_week'] = df['charttime'].dt.weekday
    return df

def compute_deltas(arr):
    # arr: (T, F) -> returns (T, F) deltas with first row zeros
    deltas = np.zeros_like(arr)
    deltas[1:] = arr[1:] - arr[:-1]
    return deltas

def normalize_window(window, means=None, stds=None):
    # window: (W, F)
    if means is None or stds is None:
        return (window - window.mean(axis=0)) / (window.std(axis=0) + 1e-6)
    return (window - means) / (stds + 1e-6)

