# EMR-Based Early Sepsis Prediction

A comprehensive dashboarded ML pipeline for early sepsis warning in ICU-like data. Includes preprocessing, rich feature engineering, LSTM/GRU/attention models with MC Dropout uncertainty, robust training utilities, and an interactive Streamlit UI.

## 🌟 Features
1) Non-linear sequence modeling
- Models: LSTM, GRU, Attentive BiLSTM
- MC Dropout for uncertainty; occlusion-based feature importance
- Smoothing and thresholding controls to explore alerts

2) Data prep & feature engineering
- Hourly resampling, windowing (default 12) with prediction horizon (default 6)
- Optional per-feature temporal deltas
- Scaling and serialized artifacts for reproducibility

3) Interactive dashboard (Streamlit)
- Live risk trajectories, uncertainty bands, gauge snapshot
- Feature selector for vitals/labs; smoothing toggle; MC sample control
- Model/ckpt auto-matching across attn/lstm/gru

4) Synthetic data for fast demos
- Generates multi-patient time series with injected late-onset sepsis patterns

## 🚀 Quick Start (synthetic)
```bash
# 1) Generate synthetic data
python synthetic/synthetic_data.py

# 2) Preprocess (adds delta features)
python src/data_preprocessing.py --input data/raw --out data/processed --window 12 --horizon 6 --add-deltas

# 3) Train (attention default)
python src/train.py --data data/processed --epochs 8 --batch 64 --model attn --patience 4

# 4) Launch dashboard
streamlit run src/streamlit_app.py --server.port 8501
```

## 📁 Project Structure
- `src/`
  - `data_preprocessing.py` — ingest CSVs, resample, window, scale, optional deltas
  - `train.py` — train LSTM/GRU/attn with early stopping, LR decay, grad clipping, pos_weight, ckpt path
  - `evaluate.py` — MC Dropout eval + calibration plot
  - `models.py` — LSTM/GRU/attentive encoders
  - `streamlit_app.py` — dashboard with smoothing, uncertainty band, gauge, occlusion importance
  - `features.py` — feature utilities
  - `utils.py` — loaders, metrics, save helpers
- `synthetic/` — `synthetic_data.py` generator
- `data/raw/` — input CSVs (`synthetic.csv` by default)
- `data/processed/` — numpy/pkl outputs + scaler (created after preprocessing)
- `saved_models/` — checkpoints (`best.pt`, `best_lstm.pt`, `best_gru.pt`)
- `configs/` — optional configs

## 🔧 Data Pipeline
- Required columns: `patient_id`, `charttime`, vitals/labs…, optional `sepsis_label`
- Hourly resample → ffill/bfill → windowing (W=12 default) → horizon (H=6 default)
- Optional `--add-deltas` adds first-order differences per feature
- Outputs: `X.npy`, `y.npy`, `ids.pkl`, `times.pkl`, `features.pkl`, `X_scaled.npy`, `scaler.pkl`

## 🧠 Training
Key flags:
- `--model {lstm,gru,attn}`, `--hidden/--layers/--dropout`
- Early stopping (`--patience`), LR decay (`--scheduler-gamma`), grad clipping (`--grad-clip`)
- Class imbalance: auto `pos_weight` (override `--pos-weight`)
- Checkpoint path: `--ckpt` (default `saved_models/best.pt`)

Examples:
```bash
# Attention (default ckpt)
python src/train.py --data data/processed --model attn --epochs 8 --patience 4

# LSTM
python src/train.py --data data/processed --model lstm --ckpt saved_models/best_lstm.pt

# GRU
python src/train.py --data data/processed --model gru --ckpt saved_models/best_gru.pt
```

## 📈 Evaluation
```bash
python src/evaluate.py --data data/processed --ckpt saved_models/best.pt --model attn --mc-samples 30
```
Outputs ROC/PR and a calibration plot; MC samples keep dropout active to estimate uncertainty.

## 🖥️ Dashboard (Streamlit)
Run:
```bash
streamlit run src/streamlit_app.py --server.port 8501
```
Sidebar:
- Model/ckpt auto-match (`attn`→`best.pt`, `lstm`→`best_lstm.pt`, `gru`→`best_gru.pt`)
- Risk threshold, MC samples, windows shown
- Smoothing toggle + window, uncertainty band toggle
- Feature selector for trends

Views:
- Snapshot: latest/max risk, avg uncertainty, gauge vs threshold
- Trends: selected feature over time
- Risk & Uncertainty: trajectory with optional band and threshold line
- Feature importance: occlusion on latest window (Δ risk when flattened)

## 🧪 Notes
- PYTHONPATH: set to repo root when running scripts/Streamlit if needed.
- Synthetic data injects sepsis-like patterns near the end for ~20% of patients; earlier windows and higher thresholds yield lower risk.

