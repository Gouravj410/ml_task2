"""
Interactive Model Evaluation Dashboard for Credit Card Fraud Detection.

Loads precomputed evaluation artifacts from `models/` produced by
`notebooks/Model_Evaluation_Analysis.ipynb` (never retrains models on startup).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# ---------------------------------------------------------------------------
# Page Configuration & Minimal Professional Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Model Evaluation & Model Cards Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .section-header {
            border-bottom: 2px solid #E5E7EB;
            padding-bottom: 0.35rem;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
        }
        .model-card {
            border: 1px solid #D1D5DB;
            border-radius: 8px;
            padding: 1.25rem;
            background-color: #F9FAFB;
            color: #111827;
            height: 100%;
        }
        .model-card h4 {
            margin-top: 0;
            color: #1E3A8A;
        }
        .model-card ul {
            margin-bottom: 0.6rem;
            padding-left: 1.2rem;
        }
        @media (prefers-color-scheme: dark) {
            .model-card {
                background-color: #1F2937;
                border-color: #374151;
                color: #F3F4F6;
            }
            .model-card h4 {
                color: #93C5FD;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
SUMMARY_PATH = MODELS_DIR / "evaluation_summary.json"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.npz"


# ---------------------------------------------------------------------------
# Cached Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_evaluation_artifacts():
    """Load precomputed evaluation JSON and test-set probability arrays."""
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    npz = np.load(PREDICTIONS_PATH)
    predictions = {
        "y_test": npz["y_test"],
        "Logistic Regression": npz["y_prob_lr"],
        "Random Forest": npz["y_prob_rf"],
    }
    return summary, predictions


@st.cache_resource
def load_model_pipelines():
    """Load saved scikit-learn Pipeline artifacts to confirm artifact integrity."""
    lr_path = MODELS_DIR / "logistic_regression.joblib"
    rf_path = MODELS_DIR / "random_forest.joblib"
    if not lr_path.exists() or not rf_path.exists():
        return {}
    return {
        "Logistic Regression": joblib.load(lr_path),
        "Random Forest": joblib.load(rf_path),
    }


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute binary metrics and confusion matrix counts at a chosen threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def render_section_title(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-header"><h3>{title}</h3></div>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


# ---------------------------------------------------------------------------
# Artifact Verification
# ---------------------------------------------------------------------------
if not SUMMARY_PATH.exists() or not PREDICTIONS_PATH.exists():
    st.error(
        "Evaluation artifacts not found in `models/`. Please execute "
        "`notebooks/Model_Evaluation_Analysis.ipynb` first to train the models "
        "and generate `evaluation_summary.json` and `test_predictions.npz`."
    )
    st.stop()

summary, predictions = load_evaluation_artifacts()
loaded_models = load_model_pipelines()
y_test = predictions["y_test"]
model_names = ["Logistic Regression", "Random Forest"]


# ---------------------------------------------------------------------------
# Sidebar Navigation & Interactive Controls
# ---------------------------------------------------------------------------
st.sidebar.title("Navigation & Controls")

SECTIONS = [
    "All Sections (Overview)",
    "A. Dataset Overview",
    "B. Model Performance Overview",
    "C. Confusion Matrix & Threshold",
    "D. ROC Curve Comparison",
    "E. Metrics Comparison Table",
    "F. Model Cards",
    "G. Model Selection Analysis",
]
selected_section = st.sidebar.radio("Jump to Section", SECTIONS, index=0)

st.sidebar.divider()
st.sidebar.subheader("Interactive Evaluation Controls")

selected_model = st.sidebar.selectbox(
    "Select Model for Confusion Matrix",
    options=model_names,
    index=1,
)

threshold = st.sidebar.slider(
    "Classification Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.01,
    help="Adjust the probability cutoff above which a transaction is flagged as Fraud (Class 1).",
)

apply_threshold_to_overview = st.sidebar.checkbox(
    "Sync Overview Metrics with Threshold",
    value=False,
    help="When checked, Section B and Section E update dynamically to reflect the selected threshold.",
)

st.sidebar.divider()
split_info = summary["split"]
st.sidebar.caption(
    f"**Test Partition:** {split_info['test_total']:,} transactions "
    f"({split_info['test_legitimate']:,} legitimate, {split_info['test_fraud']:,} fraud). "
    f"Loaded directly from saved artifacts (`random_state={split_info['random_state']}`)."
)


# ---------------------------------------------------------------------------
# Dashboard Header
# ---------------------------------------------------------------------------
st.title("Credit Card Fraud Detection — Model Evaluation Dashboard")
st.markdown(
    "An interactive model evaluation and model-card workbench comparing **Logistic Regression** "
    "and **Random Forest** trained on the real-world imbalanced ULB Credit Card Fraud dataset."
)


def show_section(label: str) -> bool:
    return selected_section == "All Sections (Overview)" or selected_section == label


# ---------------------------------------------------------------------------
# Section A: Dataset Overview
# ---------------------------------------------------------------------------
if show_section("A. Dataset Overview"):
    render_section_title(
        "Section A: Dataset Overview",
        "Raw dataset statistics from the ULB Credit Card Fraud Detection benchmark (`mlg-ulb/creditcardfraud`).",
    )
    ds_raw = summary["dataset_raw"]
    ds_clean = summary["dataset_clean"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{ds_raw['total_transactions']:,}")
    c2.metric("Legitimate Transactions (0)", f"{ds_raw['legitimate_transactions']:,}")
    c3.metric("Fraudulent Transactions (1)", f"{ds_raw['fraudulent_transactions']:,}")
    c4.metric("Fraud Percentage", f"{ds_raw['fraud_percentage']:.4f}%")

    col_chart, col_notes = st.columns([2, 1])
    with col_chart:
        scale_choice = st.radio(
            "Y-Axis Scale",
            options=["Logarithmic Scale", "Linear Scale"],
            horizontal=True,
            key="dist_scale",
        )
        fig_dist = go.Figure(
            data=[
                go.Bar(
                    x=["Legitimate (Class 0)", "Fraudulent (Class 1)"],
                    y=[ds_raw["legitimate_transactions"], ds_raw["fraudulent_transactions"]],
                    marker_color=["#2563EB", "#DC2626"],
                    text=[
                        f"{ds_raw['legitimate_transactions']:,} ({100 - ds_raw['fraud_percentage']:.3f}%)",
                        f"{ds_raw['fraudulent_transactions']:,} ({ds_raw['fraud_percentage']:.3f}%)",
                    ],
                    textposition="outside",
                )
            ]
        )
        fig_dist.update_layout(
            title="Class Distribution (Severe Imbalance: ~578:1)",
            yaxis_title="Transaction Count",
            yaxis_type="log" if scale_choice == "Logarithmic Scale" else "linear",
            height=380,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_dist, width="stretch")

    with col_notes:
        st.markdown("#### Preprocessing & Split Integrity")
        st.markdown(
            f"- **Missing values:** {ds_raw['missing_values']}\n"
            f"- **Exact duplicates removed:** {ds_raw['duplicate_rows']:,} "
            f"({ds_raw['duplicate_legit']:,} legit, {ds_raw['duplicate_fraud']:,} fraud)\n"
            f"- **Deduplicated modeling set:** {ds_clean['total_transactions']:,} rows "
            f"({ds_clean['fraudulent_transactions']:,} frauds, {ds_clean['fraud_percentage']:.4f}%)\n"
            f"- **Stratified Split (80/20):** {split_info['train_total']:,} train / {split_info['test_total']:,} test\n"
            f"- **Test set untouched:** Never balanced or resampled."
        )


# ---------------------------------------------------------------------------
# Section B: Model Performance Overview
# ---------------------------------------------------------------------------
if show_section("B. Model Performance Overview"):
    active_thresh = threshold if apply_threshold_to_overview else 0.50
    render_section_title(
        "Section B: Model Performance Overview",
        f"Test-set evaluation metrics at classification threshold = {active_thresh:.2f} "
        f"(ROC-AUC is threshold-independent).",
    )

    col_lr, col_rf = st.columns(2)
    for col, m_name, accent in [(col_lr, "Logistic Regression", "blue"), (col_rf, "Random Forest", "green")]:
        m_info = summary["models"][m_name]
        if apply_threshold_to_overview:
            dyn = compute_threshold_metrics(y_test, predictions[m_name], threshold)
            prec, rec, f1 = dyn["precision"], dyn["recall"], dyn["f1_score"]
        else:
            prec = m_info["metrics"]["precision"]
            rec = m_info["metrics"]["recall"]
            f1 = m_info["metrics"]["f1_score"]
        auc = m_info["metrics"]["roc_auc"]

        with col:
            st.markdown(f"#### {m_name}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{prec:.4f}")
            m2.metric("Recall", f"{rec:.4f}")
            m3.metric("F1-score", f"{f1:.4f}")
            m4.metric("ROC-AUC", f"{auc:.4f}")


# ---------------------------------------------------------------------------
# Section C: Confusion Matrix & Threshold Analysis
# ---------------------------------------------------------------------------
if show_section("C. Confusion Matrix & Threshold"):
    render_section_title(
        "Section C: Interactive Confusion Matrix & Threshold Analysis",
        f"Inspecting **{selected_model}** at classification threshold **{threshold:.2f}** "
        "(adjust controls in the left sidebar).",
    )

    cm_stats = compute_threshold_metrics(y_test, predictions[selected_model], threshold)
    z = np.array([[cm_stats["tn"], cm_stats["fp"]], [cm_stats["fn"], cm_stats["tp"]]])
    total_test = z.sum()
    annotations = [
        [
            f"True Negative (TN)<br>{cm_stats['tn']:,}<br>({cm_stats['tn']/total_test*100:.2f}%)",
            f"False Positive (FP)<br>{cm_stats['fp']:,}<br>({cm_stats['fp']/total_test*100:.2f}%)",
        ],
        [
            f"False Negative (FN)<br>{cm_stats['fn']:,}<br>({cm_stats['fn']/total_test*100:.2f}%)",
            f"True Positive (TP)<br>{cm_stats['tp']:,}<br>({cm_stats['tp']/total_test*100:.2f}%)",
        ],
    ]

    col_hm, col_detail = st.columns([3, 2])
    with col_hm:
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z,
                x=["Predicted Legitimate (0)", "Predicted Fraud (1)"],
                y=["Actual Legitimate (0)", "Actual Fraud (1)"],
                colorscale="Blues" if selected_model == "Logistic Regression" else "Greens",
                showscale=True,
                text=annotations,
                texttemplate="%{text}",
                textfont={"size": 13},
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title=f"{selected_model} Confusion Matrix (Threshold = {threshold:.2f})",
            yaxis=dict(autorange="reversed"),
            height=420,
            margin=dict(t=55, b=40, l=40, r=20),
        )
        st.plotly_chart(fig_cm, width="stretch")

    with col_detail:
        st.markdown("#### Outcome Breakdown")
        k1, k2 = st.columns(2)
        k1.metric("True Positives (Fraud Caught)", f"{cm_stats['tp']:,}")
        k2.metric("False Negatives (Fraud Missed)", f"{cm_stats['fn']:,}")
        k3, k4 = st.columns(2)
        k3.metric("False Positives (False Alarms)", f"{cm_stats['fp']:,}")
        k4.metric("True Negatives (Legit Cleared)", f"{cm_stats['tn']:,}")

        st.divider()
        st.markdown("#### Live Threshold Metrics")
        t1, t2, t3 = st.columns(3)
        t1.metric("Precision", f"{cm_stats['precision']:.4f}")
        t2.metric("Recall", f"{cm_stats['recall']:.4f}")
        t3.metric("F1-score", f"{cm_stats['f1_score']:.4f}")

        st.info(
            "Lowering the threshold increases **Recall** (fewer missed frauds) at the cost of "
            "more **False Positives**. Raising the threshold improves **Precision** (fewer false alarms) "
            "but increases **False Negatives**."
        )


# ---------------------------------------------------------------------------
# Section D: ROC Curve Comparison
# ---------------------------------------------------------------------------
if show_section("D. ROC Curve Comparison"):
    render_section_title(
        "Section D: ROC Curve Comparison",
        "Threshold-independent ranking performance across False Positive Rate and True Positive Rate.",
    )

    lr_roc = summary["models"]["Logistic Regression"]["roc_curve"]
    rf_roc = summary["models"]["Random Forest"]["roc_curve"]
    lr_auc = summary["models"]["Logistic Regression"]["metrics"]["roc_auc"]
    rf_auc = summary["models"]["Random Forest"]["metrics"]["roc_auc"]

    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=lr_roc["fpr"],
            y=lr_roc["tpr"],
            mode="lines",
            name=f"Logistic Regression (ROC-AUC = {lr_auc:.4f})",
            line=dict(color="#2563EB", width=2.5),
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=rf_roc["fpr"],
            y=rf_roc["tpr"],
            mode="lines",
            name=f"Random Forest (ROC-AUC = {rf_auc:.4f})",
            line=dict(color="#059669", width=2.5),
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (ROC-AUC = 0.5000)",
            line=dict(color="#6B7280", width=1.5, dash="dash"),
        )
    )
    fig_roc.update_layout(
        title="Receiver Operating Characteristic (ROC) Curves",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.02]),
        legend=dict(x=0.52, y=0.08, bgcolor="rgba(255,255,255,0.85)", bordercolor="#D1D5DB", borderwidth=1),
        height=460,
        margin=dict(t=55, b=45, l=50, r=30),
    )
    st.plotly_chart(fig_roc, width="stretch")


# ---------------------------------------------------------------------------
# Section E: Metrics Comparison Table
# ---------------------------------------------------------------------------
if show_section("E. Metrics Comparison Table"):
    active_thresh = threshold if apply_threshold_to_overview else 0.50
    render_section_title(
        "Section E: Metrics Comparison Table",
        f"Consolidated model metrics at threshold = {active_thresh:.2f}. Best value per metric is highlighted.",
    )

    rows = []
    for m_name in model_names:
        m_info = summary["models"][m_name]
        if apply_threshold_to_overview:
            dyn = compute_threshold_metrics(y_test, predictions[m_name], threshold)
            prec, rec, f1 = dyn["precision"], dyn["recall"], dyn["f1_score"]
        else:
            prec = m_info["metrics"]["precision"]
            rec = m_info["metrics"]["recall"]
            f1 = m_info["metrics"]["f1_score"]
        rows.append(
            {
                "Model": m_name,
                "Precision": prec,
                "Recall": rec,
                "F1-score": f1,
                "ROC-AUC": m_info["metrics"]["roc_auc"],
            }
        )

    comp_df = pd.DataFrame(rows)
    metric_cols = ["Precision", "Recall", "F1-score", "ROC-AUC"]

    def highlight_best(s: pd.Series):
        is_max = s == s.max()
        return ["background-color: #D1FAE5; color: #065F46; font-weight: bold;" if v else "" for v in is_max]

    styled = (
        comp_df.style.format({col: "{:.4f}" for col in metric_cols})
        .apply(highlight_best, subset=metric_cols)
    )
    st.dataframe(styled, width="stretch", hide_index=True)

    # Interactive Grouped Bar Chart
    fig_bar = go.Figure()
    colors = {"Logistic Regression": "#2563EB", "Random Forest": "#059669"}
    for _, row in comp_df.iterrows():
        fig_bar.add_trace(
            go.Bar(
                name=row["Model"],
                x=metric_cols,
                y=[row[c] for c in metric_cols],
                marker_color=colors[row["Model"]],
                text=[f"{row[c]:.4f}" for c in metric_cols],
                textposition="outside",
            )
        )
    fig_bar.update_layout(
        barmode="group",
        title=f"Metric Comparison Across Models (Threshold = {active_thresh:.2f})",
        yaxis=dict(title="Score", range=[0, 1.12]),
        height=390,
        margin=dict(t=50, b=35, l=40, r=20),
    )
    st.plotly_chart(fig_bar, width="stretch")


# ---------------------------------------------------------------------------
# Section F: Model Cards
# ---------------------------------------------------------------------------
if show_section("F. Model Cards"):
    render_section_title(
        "Section F: Standardized Model Cards",
        "Transparent documentation of model architecture, data provenance, imbalance handling, metrics, and risks.",
    )

    ds_raw = summary["dataset_raw"]
    ds_clean = summary["dataset_clean"]
    dataset_blurb = (
        f"ULB Credit Card Fraud Detection ({ds_raw['total_transactions']:,} raw records, "
        f"{ds_clean['total_transactions']:,} deduplicated; {ds_clean['fraudulent_transactions']:,} "
        f"frauds / {ds_clean['fraud_percentage']:.4f}%; 30 features: Time, V1-V28, Amount; "
        f"80/20 stratified split, test set untouched)."
    )

    card_cols = st.columns(2)
    for col, m_name in zip(card_cols, model_names):
        card = summary["models"][m_name]
        cfg = ", ".join(f"{k}={v}" for k, v in card["training_configuration"].items())
        m = card["metrics"]
        strengths_html = "".join(f"<li>{item}</li>" for item in card["strengths"])
        limitations_html = "".join(f"<li>{item}</li>" for item in card["limitations"])
        considerations_html = "".join(f"<li>{item}</li>" for item in card["considerations"])

        with col:
            st.markdown(
                f"""
                <div class="model-card">
                    <h4>{card['model_name']}</h4>
                    <p><strong>Model Type:</strong> {card['model_type']}</p>
                    <p><strong>Dataset Information:</strong> {dataset_blurb}</p>
                    <p><strong>Intended Use:</strong> {card['intended_use']}</p>
                    <p><strong>Training Configuration:</strong> <code>{cfg}</code> (trained in {card['training_time_sec']}s)</p>
                    <p><strong>Class Imbalance Handling:</strong> {card['imbalance_handling']}</p>
                    <p><strong>Evaluation Metrics (Threshold 0.50):</strong>
                        Precision = <b>{m['precision']:.4f}</b> |
                        Recall = <b>{m['recall']:.4f}</b> |
                        F1-score = <b>{m['f1_score']:.4f}</b> |
                        ROC-AUC = <b>{m['roc_auc']:.4f}</b>
                    </p>
                    <p><strong>Strengths:</strong></p>
                    <ul>{strengths_html}</ul>
                    <p><strong>Limitations:</strong></p>
                    <ul>{limitations_html}</ul>
                    <p><strong>Important Considerations:</strong></p>
                    <ul>{considerations_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Section G: Model Selection Analysis
# ---------------------------------------------------------------------------
if show_section("G. Model Selection Analysis"):
    render_section_title(
        "Section G: Automated Model Selection Analysis",
        "Data-driven synthesis generated from actual held-out test metrics (no single-metric selection).",
    )

    lr_m = summary["models"]["Logistic Regression"]["metrics"]
    rf_m = summary["models"]["Random Forest"]["metrics"]
    lr_cm = summary["models"]["Logistic Regression"]["confusion_matrix"]
    rf_cm = summary["models"]["Random Forest"]["confusion_matrix"]

    def winner_text(metric_key: str, label: str):
        lr_val = lr_m[metric_key]
        rf_val = rf_m[metric_key]
        if rf_val > lr_val:
            return "Random Forest", rf_val, lr_val, rf_val - lr_val, label
        return "Logistic Regression", lr_val, rf_val, lr_val - rf_val, label

    p_win = winner_text("precision", "Precision")
    r_win = winner_text("recall", "Recall")
    f_win = winner_text("f1_score", "F1-score")
    a_win = winner_text("roc_auc", "ROC-AUC")

    st.markdown(
        f"""
        #### Metric-by-Metric Breakdown (Default 0.50 Threshold)
        - **Higher Precision — {p_win[0]}** (`{p_win[1]:.4f}` vs `{p_win[2]:.4f}`, +{p_win[3]:.4f}):
          Random Forest produces only **{rf_cm['fp']:,}** false alarms across {split_info['test_legitimate']:,} legitimate transactions,
          whereas Logistic Regression generates **{lr_cm['fp']:,}** false alarms.
        - **Higher Recall — {r_win[0]}** (`{r_win[1]:.4f}` vs `{r_win[2]:.4f}`, +{r_win[3]:.4f}):
          Logistic Regression detects **{lr_cm['tp']:,}** of {split_info['test_fraud']:,} frauds (missing **{lr_cm['fn']:,}**),
          while Random Forest detects **{rf_cm['tp']:,}** frauds (missing **{rf_cm['fn']:,}**).
        - **Higher F1-score — {f_win[0]}** (`{f_win[1]:.4f}` vs `{f_win[2]:.4f}`, +{f_win[3]:.4f}):
          Random Forest achieves a much stronger harmonic balance between precision and recall because it avoids flooding investigators with false positives.
        - **Higher ROC-AUC — {a_win[0]}** (`{a_win[1]:.4f}` vs `{a_win[2]:.4f}`, +{a_win[3]:.4f}):
          Logistic Regression ranks fraud risk slightly better across all possible operating thresholds globally.

        #### Recommendation & Operational Trade-off
        Because **no single metric captures all fraud-detection costs**, model selection depends on deployment action:
        1. **For Automated Transaction Declines (Customer-Facing):** **Random Forest** is preferred because its {rf_m['precision']*100:.2f}% precision avoids blocking legitimate cardholders while maintaining a strong {rf_m['f1_score']:.4f} F1-score. Lowering its decision threshold (testable in **Section C**) recovers additional recall with minimal false-alarm growth.
        2. **For Two-Stage Risk Scoring / Manual Audit Queues:** **Logistic Regression** provides strong global ranking (ROC-AUC = {lr_m['roc_auc']:.4f}) and high sensitivity ({lr_m['recall']*100:.2f}% recall), provided its classification threshold is tuned upward above `0.50` to cap analyst alert volume.
        """
    )
