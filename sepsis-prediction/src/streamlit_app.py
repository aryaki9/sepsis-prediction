# src/streamlit_app.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import joblib
import numpy as np
from pathlib import Path
from src.utils import load_numpy
from src.models import LSTMClassifier, GRUClassifier, AttentiveRNNClassifier
import torch
import plotly.graph_objects as go

st.set_page_config(layout='wide', page_title='Sepsis Early Warning')

DATA_DIR = st.sidebar.text_input('Processed data dir', 'data/processed')
MODEL_TYPE = st.sidebar.selectbox('Model type', ['attn', 'lstm', 'gru'], index=0)
default_ckpt = 'saved_models/best.pt' if MODEL_TYPE == 'attn' else ('saved_models/best_lstm.pt' if MODEL_TYPE == 'lstm' else 'saved_models/best_gru.pt')
MODEL_PATH = st.sidebar.text_input('Model checkpoint', default_ckpt)
THRESH = st.sidebar.slider('Risk threshold', 0.1, 0.9, 0.5)
MC_SAMPLES = st.sidebar.slider('MC Dropout samples', 1, 50, 20)
WINDOWS_TO_SHOW = st.sidebar.slider('Windows shown', 12, 96, 48, step=12)
SMOOTH = st.sidebar.checkbox('Smooth risk (rolling mean)', value=True)
SMOOTH_K = st.sidebar.slider('Smoothing window', 1, 9, 3, step=2)
SHOW_UNCERT = st.sidebar.checkbox('Show uncertainty band', value=True)

@st.cache_data
def load_data(p):
    return load_numpy(p)


def build_model(kind, input_size):
    if kind == 'gru':
        return GRUClassifier(input_size=input_size)
    if kind == 'attn':
        return AttentiveRNNClassifier(input_size=input_size)
    return LSTMClassifier(input_size=input_size)


def smooth(arr, k):
    if k <= 1:
        return arr
    kernel = np.ones(k) / k
    return np.convolve(arr, kernel, mode='same')

try:
    X, y, ids, times, features = load_data(DATA_DIR)
except Exception as e:
    st.error(f'Could not load data: {e}')
    st.stop()

unique_ids = sorted(set(ids))
sel = st.selectbox('Select patient id', unique_ids)
mask = [i for i, pid in enumerate(ids) if pid == sel]

if not mask:
    st.warning('No windows for this patient')
else:
    idxs = mask[-WINDOWS_TO_SHOW:]
    feat_name = st.selectbox('Feature to visualize', features, index=0)
    feat_idx = features.index(feat_name)
    series = X[idxs, -1, feat_idx]
    time_axis = [str(t) for t in np.array(times)[idxs]]

    model = build_model(MODEL_TYPE, input_size=X.shape[2])
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    except Exception as e:
        st.warning('Model not found or failed to load: ' + str(e))

    patient_X = torch.tensor(X[mask], dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        logits = model(patient_X)
        probs = torch.sigmoid(logits).numpy()
    mean_p = probs
    if MC_SAMPLES > 1:
        model.train()
        outs = []
        for _ in range(MC_SAMPLES):
            with torch.no_grad():
                outs.append(torch.sigmoid(model(patient_X)).numpy())
        arr = np.stack(outs, 0)
        mean_p = arr.mean(0)
        std_p = arr.std(0)
    else:
        std_p = np.zeros_like(mean_p)

    mean_p_s = smooth(mean_p, SMOOTH_K) if SMOOTH else mean_p
    std_p_s = std_p if SHOW_UNCERT else np.zeros_like(std_p)

    cols_top = st.columns([1.6, 1])
    with cols_top[0]:
        fig_feat = go.Figure()
        fig_feat.add_trace(go.Scatter(x=time_axis, y=series, mode='lines+markers', name=feat_name))
        fig_feat.update_layout(title=f'{feat_name} over time', xaxis_title='time', yaxis_title=feat_name)
        st.plotly_chart(fig_feat, use_container_width=True, key='feat_main')
    with cols_top[1]:
        latest_risk = float(mean_p_s[-1])
        max_risk = float(mean_p_s.max())
        mean_uncert = float(std_p_s.mean())
        st.markdown('#### Snapshot')
        st.metric('Latest risk', f'{latest_risk:.2f}', delta=f'{(latest_risk-THRESH):+.2f} vs thresh')
        st.metric('Max risk (windowed)', f'{max_risk:.2f}')
        st.metric('Avg uncertainty', f'{mean_uncert:.3f}')
        gauge = go.Figure(go.Indicator(
            mode='gauge+number',
            value=latest_risk,
            gauge={
                'axis': {'range': [0, 1]},
                'threshold': {'line': {'color': 'red', 'width': 3}, 'value': THRESH},
                'steps': [
                    {'range': [0, THRESH], 'color': '#c7f0c2'},
                    {'range': [THRESH, 1], 'color': '#ffd2d2'},
                ],
            },
            number={'valueformat': '.2f'},
            title={'text': 'Latest risk vs threshold'},
        ))
        st.plotly_chart(gauge, use_container_width=True)

    tab_trend, tab_risk, tab_imp = st.tabs(['Trends', 'Risk & Uncertainty', 'Feature importance'])

    with tab_trend:
        st.markdown('**Selected feature**')
        st.plotly_chart(fig_feat, use_container_width=True, key='feat_tab')

    with tab_risk:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=[str(t) for t in np.array(times)[mask]], y=mean_p_s, mode='lines', name='risk'))
        if SHOW_UNCERT and MC_SAMPLES > 1:
            fig2.add_trace(go.Scatter(
                x=[str(t) for t in np.array(times)[mask]],
                y=mean_p_s + std_p_s,
                mode='lines',
                line={'width': 0},
                showlegend=False,
                hoverinfo='skip',
            ))
            fig2.add_trace(go.Scatter(
                x=[str(t) for t in np.array(times)[mask]],
                y=mean_p_s - std_p_s,
                mode='lines',
                line={'width': 0},
                fill='tonexty',
                fillcolor='rgba(31,119,180,0.15)',
                name='uncertainty band',
            ))
        fig2.add_hline(y=THRESH, line_dash='dash', line_color='red', annotation_text='threshold', annotation_position='top left')
        fig2.update_layout(title='Risk trajectory', xaxis_title='time', yaxis_title='risk')
        st.plotly_chart(fig2, use_container_width=True, key='risk_tab')

    with tab_imp:
        st.markdown('Occlusion on latest window')
        latest_window = patient_X[-1:].clone()
        base_prob = float(torch.sigmoid(model(latest_window)).item())
        importance = []
        for i, fname in enumerate(features):
            occluded = latest_window.clone()
            occluded[:, :, i] = occluded[:, :, i].mean()
            with torch.no_grad():
                p = torch.sigmoid(model(occluded)).item()
            importance.append((fname, base_prob - p))
        importance = sorted(importance, key=lambda x: x[1], reverse=True)
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=[f for f, _ in importance], y=[v for _, v in importance]))
        fig_bar.update_layout(xaxis_title='Feature', yaxis_title='Δ risk when occluded')
        st.plotly_chart(fig_bar, use_container_width=True, key='bar_tab')

    above = np.where(mean_p_s > THRESH)[0]
    if len(above) > 0:
        first = above[0]
        onset_time = np.array(times)[mask][first]
        st.error(f'High Risk! Predicted onset around: {onset_time}')
    else:
        st.success('No high-risk window detected')
