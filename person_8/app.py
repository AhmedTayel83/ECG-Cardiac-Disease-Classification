"""
Person 8 — Web Application, Integration & Deployment
ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning

Run:  streamlit run app.py
"""

import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from model_integration import (
    CLASSES,
    CLASS_INFO,
    LEAD_NAMES,
    ECGPredictor,
    ECGValidationError,
    generate_sample_ecg,
    parse_uploaded_file,
    validate_and_prepare,
)

st.set_page_config(
    page_title="ECG Cardiac Disease Classification",
    page_icon="🫀",
    layout="wide",
)

CLASS_COLORS = {
    "NORM": "#22c55e",
    "MI": "#ef4444",
    "STTC": "#f59e0b",
    "CD": "#8b5cf6",
    "HYP": "#06b6d4",
}

st.markdown(
    """
    <style>
      .hero {
        background: linear-gradient(120deg, #0f172a 0%, #123a5f 55%, #0e7490 100%);
        border-radius: 18px; padding: 28px 32px; color: #fff;
        margin-bottom: 18px;
      }
      .hero h1 { margin: 0 0 6px 0; font-size: 1.9rem; line-height: 1.25; }
      .hero p  { margin: 0; opacity: .88; font-size: 1rem; }
      .prob-card {
        border: 1px solid rgba(128,128,128,.25); border-radius: 14px;
        padding: 14px 16px; margin-bottom: 10px;
      }
      .prob-head { display:flex; justify-content:space-between; align-items:center; }
      .prob-name { font-weight: 700; font-size: 1.05rem; }
      .prob-sub  { opacity: .75; font-size: .85rem; }
      .prob-val  { font-weight: 800; font-size: 1.25rem; }
      .bar-bg { height: 12px; border-radius: 999px; margin-top: 10px;
                background: rgba(128,128,128,.22); position: relative; }
      .bar-fill { height: 12px; border-radius: 999px; }
      .thr-mark { position:absolute; top:-3px; width:3px; height:18px;
                  background:#111827; border-radius:2px; opacity:.75; }
      .badge { display:inline-block; padding:2px 10px; border-radius:999px;
               font-size:.78rem; font-weight:700; color:#fff; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> ECGPredictor:
    """Load the model once and reuse it across reruns / sessions."""
    return ECGPredictor()


predictor = get_predictor()

# ---------------------------------------------------------------- hero ----
st.markdown(
    """
    <div class="hero">
      <h1>🫀 ECG-Based Multi-Label Cardiac Disease Classification</h1>
      <p>Upload a 10-second, 12-lead ECG recording and the deep-learning model
      estimates the probability of five cardiac categories at the same time:
      <b>NORM · MI · STTC · CD · HYP</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if predictor.mode == "demo":
    st.warning(
        "**Demo mode** — no trained model was found, so the probabilities "
        "below are placeholders for interface testing only. Place this "
        "`person_8/` folder inside the team repo (next to `Cnn_model/`, "
        "`ECG_Preprocessing/` and `evaluation/`), or drop `cnn_best.pth` + "
        "`normalization_stats.npz` + `thresholds.json` into `model_files/`, "
        "then restart the app — no code change needed."
    )
else:
    st.success(f"Trained model connected: **{predictor.model_name}**")

for warning in predictor.load_warnings:
    st.warning(warning)

# ------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("⚙️ Settings")
    sampling_rate = st.selectbox(
        "Recording sampling rate (Hz)",
        options=[100, 500, 250, 1000],
        index=0,
        help="PTB-XL low-resolution records are 100 Hz; high-resolution are 500 Hz. "
             "The signal is resampled to 100 Hz × 10 s = 1000 samples per lead.",
    )
    st.markdown("**Decision thresholds** (tuned by Person 7 on validation data)")
    thresholds = []
    for cls, default in zip(CLASSES, predictor.thresholds):
        thresholds.append(
            st.slider(f"{cls} threshold", 0.05, 0.95, float(default), 0.01,
                      key=f"thr_{cls}")
        )
    st.divider()
    st.markdown(
        "**Input format**\n\n"
        "- CSV / TXT / NPY file\n"
        "- 12 leads × 10 seconds\n"
        "- Shape `(1000, 12)` at 100 Hz or `(5000, 12)` at 500 Hz\n"
        "- Optional header row with lead names "
        "(`I, II, III, aVR, aVL, aVF, V1–V6`)"
    )
    template = pd.DataFrame(
        generate_sample_ecg(seed=3).T, columns=LEAD_NAMES)
    st.download_button(
        "⬇️ Download sample CSV template",
        data=template.to_csv(index=False).encode(),
        file_name="sample_ecg_template.csv",
        mime="text/csv",
    )

# --------------------------------------------------------------- input ----
st.subheader("1) Upload ECG Recording")
st.caption("12-lead ECG · 10 seconds")

col_upload, col_sample = st.columns([3, 1])
with col_upload:
    uploaded = st.file_uploader(
        "Choose an ECG file (.csv, .txt, .npy)",
        type=["csv", "txt", "npy"],
        label_visibility="collapsed",
    )
with col_sample:
    use_sample = st.button("▶️ Try a sample ECG", width="stretch")

# Real PTB-XL test-set examples with known labels (sample_data/examples.json)
_example_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "sample_data")
try:
    with open(os.path.join(_example_dir, "examples.json"),
              encoding="utf-8") as _fh:
        _examples = json.load(_fh)
except Exception:  # noqa: BLE001 - examples are optional
    _examples = {}
_example_labels = {
    "— none —": None,
    **{f"{name} · true: {', '.join(meta['true_labels'])} "
       f"(PTB-XL ecg_id {meta['ecg_id']})": name
       for name, meta in sorted(_examples.items())},
}
chosen_example = st.selectbox(
    "…or load a real PTB-XL test example with known labels",
    options=list(_example_labels), index=0)

signal = None
source_name = None
input_warnings: list[str] = []
true_labels = None

try:
    if uploaded is not None:
        raw = parse_uploaded_file(uploaded.name, uploaded.getvalue())
        signal, input_warnings = validate_and_prepare(raw, sampling_rate)
        source_name = uploaded.name
    elif _example_labels[chosen_example]:
        _fname = _example_labels[chosen_example]
        with open(os.path.join(_example_dir, _fname), "rb") as _fh:
            raw = parse_uploaded_file(_fname, _fh.read())
        signal, input_warnings = validate_and_prepare(raw, 100)
        source_name = f"{_fname} (real PTB-XL test record)"
        true_labels = _examples[_fname]["true_labels"]
    elif use_sample or st.session_state.get("sample_active"):
        st.session_state["sample_active"] = True
        signal = generate_sample_ecg()
        source_name = "Built-in synthetic sample (not patient data)"
except ECGValidationError as exc:
    st.error(f"❌ Invalid ECG file: {exc}")
    st.info(
        "Expected: 12 leads over 10 seconds — for example a CSV with 12 "
        "numeric columns and 1000 rows (100 Hz) or 5000 rows (500 Hz). "
        "Download the template from the sidebar to see the exact format."
    )

if signal is None:
    st.info("👆 Upload an ECG file, or press **Try a sample ECG** to see how "
            "the results look.")
    with st.expander("ℹ️ About the five classes"):
        for cls in CLASSES:
            en, ar, desc = CLASS_INFO[cls]
            st.markdown(f"**{cls} — {en} ({ar})**: {desc}")
    st.caption(
        "⚠️ Educational / research use only. This application is a university "
        "deep-learning project and is **not** a medical diagnostic tool.")
    st.stop()

for warning in input_warnings:
    st.warning(warning)
st.caption(f"Source: **{source_name}** · shape after preparation: "
           f"12 leads × {signal.shape[1]} samples")
if true_labels:
    st.info(f"Known PTB-XL labels for this record: **{', '.join(true_labels)}** "
            "— compare with the model's prediction below. "
            "(These examples were never used in training; they are from "
            "the held-out test fold.)")

# ---------------------------------------------------------- ECG plot ------
st.subheader("2) ECG Signal (12 leads)")
fig = make_subplots(rows=6, cols=2, subplot_titles=LEAD_NAMES,
                    vertical_spacing=0.06, horizontal_spacing=0.06)
time_axis = np.arange(signal.shape[1]) / 100.0
for i, lead in enumerate(LEAD_NAMES):
    row, col = divmod(i, 2)
    fig.add_trace(
        go.Scatter(x=time_axis, y=signal[i], mode="lines",
                   line=dict(width=1.1, color="#0e7490"), name=lead,
                   hovertemplate=f"{lead}<br>t=%{{x:.2f}}s<br>%{{y:.3f}} mV<extra></extra>"),
        row=row + 1, col=col + 1,
    )
fig.update_layout(height=720, showlegend=False,
                  margin=dict(l=30, r=20, t=40, b=30),
                  xaxis_title="Time (s)")
fig.update_xaxes(title_text="Time (s)", row=6)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------- prediction ----
st.subheader("3) Predicted Probabilities")
try:
    result = predictor.predict(signal, thresholds=thresholds)
except ECGValidationError as exc:
    st.error(f"❌ Prediction failed: {exc}")
    st.stop()

for warning in result.warnings:
    st.warning(warning)

if result.predicted:
    badges = " ".join(
        f'<span class="badge" style="background:{CLASS_COLORS[c]}">{c}</span>'
        for c in result.predicted
    )
    st.markdown(f"**Predicted class(es)** (probability ≥ threshold): {badges}",
                unsafe_allow_html=True)
else:
    st.markdown("**Predicted class(es):** none reached its threshold.")

st.write("")
for cls in CLASSES:
    prob = result.probabilities[cls]
    thr = result.thresholds[cls]
    en, ar, _ = CLASS_INFO[cls]
    is_predicted = cls in result.predicted
    # NOTE: no leading indentation in this HTML — Markdown would render
    # indented lines as a code block and leak raw tags on screen.
    badge_html = (
        f'<span class="badge" style="background:{CLASS_COLORS[cls]}">'
        "PREDICTED</span>"
        if is_predicted else ""
    )
    st.markdown(
        f'<div class="prob-card" style="border-left:6px solid {CLASS_COLORS[cls]}">'
        f'<div class="prob-head"><div>'
        f'<span class="prob-name">{cls}</span>'
        f'<span class="prob-sub"> — {en} · {ar}</span> {badge_html}'
        f'</div><div class="prob-val">{prob * 100:.1f}%</div></div>'
        f'<div class="bar-bg">'
        f'<div class="bar-fill" style="width:{prob * 100:.1f}%;'
        f'background:{CLASS_COLORS[cls]}"></div>'
        f'<div class="thr-mark" style="left:{thr * 100:.1f}%" '
        f'title="Threshold {thr:.2f}"></div></div>'
        f'<div class="prob-sub">threshold = {thr:.2f} (black mark)</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------- export -----
export = {
    "source": source_name,
    "mode": result.mode,
    "model": result.model_name,
    "probabilities": result.probabilities,
    "thresholds": result.thresholds,
    "predicted_classes": result.predicted,
    "known_true_labels": true_labels,
}
col_json, col_csv = st.columns(2)
with col_json:
    st.download_button(
        "⬇️ Download results (JSON)",
        data=json.dumps(export, indent=2, ensure_ascii=False).encode(),
        file_name="ecg_prediction.json",
        mime="application/json",
        width="stretch",
    )
with col_csv:
    csv_buf = io.StringIO()
    pd.DataFrame(
        [{"class": cls,
          "probability": round(result.probabilities[cls], 4),
          "threshold": result.thresholds[cls],
          "predicted": cls in result.predicted} for cls in CLASSES]
    ).to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download results (CSV)",
        data=csv_buf.getvalue().encode(),
        file_name="ecg_prediction.csv",
        mime="text/csv",
        width="stretch",
    )

with st.expander("ℹ️ About the five classes"):
    for cls in CLASSES:
        en, ar, desc = CLASS_INFO[cls]
        st.markdown(f"**{cls} — {en} ({ar})**: {desc}")

with st.expander("🏆 Why this model? (Person 7 evaluation, validation set)"):
    st.markdown(
        "All four models were compared on the validation fold with per-class "
        "thresholds tuned on validation data only. A patient-level bootstrap "
        "showed their AUPRC differences are **not statistically significant** "
        "(every 95% CI includes 0), so the team selected the **smallest and "
        "fastest** tied model — the 1D CNN — for deployment in this app."
    )
    st.dataframe(
        pd.DataFrame(
            [
                ["1D CNN ✅ selected", 0.7525, 0.7809, 0.9286, 0.8129, "186,693", "2.4 ms"],
                ["ResNet1D", 0.7517, 0.7832, 0.9287, 0.8183, "246,213", "2.6 ms"],
                ["BiLSTM", 0.7543, 0.7856, 0.9271, 0.8164, "2,195,845", "210.3 ms"],
                ["Hybrid (ResNet+BiLSTM+Attention)", 0.7538, 0.7816, 0.9266, 0.8164, "543,045", "5.5 ms"],
            ],
            columns=["Model", "Macro F1", "Micro F1", "AUROC", "AUPRC",
                     "Parameters", "CPU latency / record"],
        ),
        hide_index=True,
        width="stretch",
    )

st.divider()
st.caption(
    "⚠️ **Disclaimer:** Educational / research use only. This application is "
    "part of a university deep-learning project (PTB-XL dataset) and is "
    "**not** a medical diagnostic tool. Results must never replace a "
    "physician's interpretation of an ECG."
)
