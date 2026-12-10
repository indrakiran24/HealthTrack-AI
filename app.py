"""Streamlit web interface for HealthTrack AI — Educational ML Symptom Checker."""

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

import src.config as config
from src.config import (
    ALL_SELECTABLE_SYMPTOMS,
    EDUCATIONAL_DISCLAIMER,
    EMERGENCY_SYMPTOMS,
    EMERGENCY_WARNING_MESSAGE,
    EMPTY_INPUT_ERROR,
    MEDICAL_ADVICE_WARNING,
    PREDICTION_FAILURE_ERROR,
    SYNTHETIC_DATA_NOTICE,
    format_symptom_name,
)
from src.predict import (
    PredictionResult,
    build_results_csv,
    load_model_artifact,
    predict_conditions,
)
from src.train_model import train_and_evaluate


st.set_page_config(
    page_title="HealthTrack AI | Educational Symptom Checker",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-header {
        background: linear-gradient(135deg, #0f4c81 0%, #1b7a8c 100%);
        color: #ffffff;
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 76, 129, 0.12);
    }
    .hero-header h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-header p {
        margin: 0;
        font-size: 0.98rem;
        color: #e6f4f8;
    }
    .disclaimer-banner {
        background-color: #fff8e6;
        border-left: 5px solid #d97706;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 1.25rem;
        color: #4a3500;
        font-size: 0.93rem;
    }
    .emergency-banner {
        background-color: #fef2f2;
        border: 2px solid #dc2626;
        border-left: 8px solid #b91c1c;
        padding: 1.15rem 1.25rem;
        border-radius: 10px;
        margin: 1rem 0;
        color: #7f1d1d;
    }
    .emergency-banner h3 {
        margin: 0 0 0.45rem 0;
        color: #991b1b;
        font-size: 1.15rem;
    }
    .prediction-card {
        background-color: #ffffff;
        border: 1px solid #dbe6f0;
        border-left: 5px solid #1b7a8c;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .prediction-card.top-rank {
        border-left: 5px solid #0f4c81;
        background-color: #f8fbff;
    }
    .prediction-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
    }
    .prediction-score {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f4c81;
    }
    .muted-note {
        color: #475569;
        font-size: 0.88rem;
    }
    @media (max-width: 640px) {
        .hero-header {
            padding: 1.1rem 1rem;
        }
        .hero-header h1 {
            font-size: 1.45rem;
        }
        .disclaimer-banner,
        .emergency-banner,
        .prediction-card {
            padding: 0.85rem 0.95rem;
        }
        .prediction-title,
        .prediction-score {
            font-size: 1rem;
        }
    }
</style>
"""


@st.cache_resource
def get_cached_model_artifact(model_path_str: str) -> Optional[Dict[str, Any]]:
    """Load the pre-trained model artifact once when the app starts."""
    path = Path(model_path_str)
    if not path.exists():
        return None
    return load_model_artifact(path)


def load_evaluation_metrics(
    artifact: Optional[Dict[str, Any]],
    metrics_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics from the artifact or JSON file."""
    if artifact and isinstance(artifact.get("metrics"), dict):
        return artifact["metrics"]
    target_path = metrics_path or config.METRICS_PATH
    if target_path.exists():
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError, ValueError):
            return None
    return None


def clear_symptom_selection() -> None:
    """Reset symptom selection and previous prediction state."""
    st.session_state["selected_symptom_keys"] = []
    st.session_state["last_result"] = None
    st.session_state["validation_error"] = ""


def clear_validation_error() -> None:
    """Clear any prior empty-input validation message when selection changes."""
    st.session_state["validation_error"] = ""


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "selected_symptom_keys" not in st.session_state:
        st.session_state["selected_symptom_keys"] = []
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "validation_error" not in st.session_state:
        st.session_state["validation_error"] = ""


def render_sidebar(metrics: Optional[Dict[str, Any]]) -> None:
    """Render educational notices, emergency info, and model overview in the sidebar."""
    with st.sidebar:
        st.header("About HealthTrack AI")
        st.info(EDUCATIONAL_DISCLAIMER)
        st.markdown(
            """
            **How it works:**
            1. Select one or more symptoms from the list.
            2. Symptoms are converted into a multi-hot numerical vector.
            3. A trained **Logistic Regression** classifier estimates condition scores via `predict_proba()`.
            4. The top 3 ranked suggestions are displayed.
            """
        )

        st.subheader("Emergency Red Flags")
        st.warning(
            "Seek immediate medical care for serious symptoms such as:\n"
            + "\n".join(f"- {format_symptom_name(s).replace(' (Emergency Red Flag)', '')}" for s in EMERGENCY_SYMPTOMS)
        )

        st.subheader("Privacy Guarantee")
        st.caption(
            "No account required. No personal information (names, phone numbers, "
            "or medical records) is collected or sent to external services."
        )

        if metrics:
            st.subheader("Synthetic Test Metrics")
            col_a, col_b = st.columns(2)
            col_a.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
            col_b.metric("F1 (Weighted)",
                         f"{metrics['f1_weighted'] * 100:.1f}%")
            st.caption(
                f"Evaluated on {metrics['test_size']} held-out synthetic cases "
                f"across {metrics['num_classes']} conditions."
            )


def render_prediction_results(result: PredictionResult) -> None:
    """Render emergency warnings, error states, or ranked prediction cards + CSV download."""
    if result.is_emergency:
        flagged = html.escape(
            ", ".join(
                format_symptom_name(s).replace(" (Emergency Red Flag)", "")
                for s in result.emergency_symptoms
            )
        )
        st.markdown(
            f"""
            <div class="emergency-banner">
                <h3>🚨 Immediate Medical Attention Recommended</h3>
                <p><strong>Flagged symptom(s):</strong> {flagged}</p>
                <p>{html.escape(EMERGENCY_WARNING_MESSAGE)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(
            "Routine model predictions are disabled when emergency symptoms are present."
        )
        return

    if not result.success:
        st.error(result.error_message or PREDICTION_FAILURE_ERROR)
        return

    num_predictions = len(result.predictions)
    condition_word = "Condition" if num_predictions == 1 else "Conditions"
    st.subheader(
        f"Top {num_predictions} Suggested {condition_word} (Educational Estimates)")
    st.caption(
        f"Generated at {result.timestamp} • {SYNTHETIC_DATA_NOTICE}"
    )

    if result.unsupported_symptoms:
        ignored = ", ".join(result.unsupported_symptoms)
        st.warning(f"Ignored unsupported symptom input(s): {ignored}")

    for item in result.predictions:
        rank = item["rank"]
        condition = html.escape(str(item["condition"]))
        confidence = float(item["confidence"])
        confidence_pct = float(item["confidence_pct"])
        card_class = "prediction-card top-rank" if rank == 1 else "prediction-card"

        st.markdown(
            f"""
            <div class="{card_class}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="prediction-title">#{rank} &nbsp; {condition}</span>
                    <span class="prediction-score">{confidence_pct:.1f}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(confidence, 0.0), 1.0))

    st.info(
        f"**Important:** {MEDICAL_ADVICE_WARNING} Confidence scores reflect relative "
        "patterns learned from a synthetic dataset and are **not** clinically validated probabilities."
    )

    csv_content = build_results_csv(
        selected_symptoms=result.selected_symptoms,
        predictions=result.predictions,
        timestamp=result.timestamp,
    )
    st.download_button(
        label="Download Results as CSV",
        data=csv_content,
        file_name="healthtrack_ai_results.csv",
        mime="text/csv",
        width="content",
    )


def render_model_evaluation_section(metrics: Optional[Dict[str, Any]]) -> None:
    """Render an expandable model evaluation and limitations section."""
    with st.expander("Model Evaluation & Synthetic Dataset Details", expanded=False):
        if not metrics:
            st.info(
                "Evaluation metrics are not available yet. Train the model to view metrics.")
            return

        st.markdown(
            "The Logistic Regression model was evaluated on a stratified 20% test split "
            "held out before fitting the multi-hot symptom encoder."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        m2.metric("Precision (Weighted)",
                  f"{metrics['precision_weighted']:.4f}")
        m3.metric("Recall (Weighted)", f"{metrics['recall_weighted']:.4f}")
        m4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted']:.4f}")

        if "confusion_matrix" in metrics and "class_labels" in metrics:
            st.markdown("**Confusion Matrix (Synthetic Test Split)**")
            labels = metrics["class_labels"]
            cm_df = pd.DataFrame(
                metrics["confusion_matrix"],
                index=[f"True: {c}" for c in labels],
                columns=[f"Pred: {c}" for c in labels],
            )
            st.dataframe(cm_df, width="stretch")

        st.warning(
            "**Dataset Limitation:** Synthetic examples are generated from simplified symptom "
            "probability profiles. High accuracy on synthetic splits does **not** imply real-world "
            "clinical diagnostic performance."
        )


def main() -> None:
    """Entrypoint for the HealthTrack AI Streamlit application."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    st.markdown(
        """
        <div class="hero-header">
            <h1>🩺 HealthTrack AI — Symptom Checker</h1>
            <p>Machine Learning-Based Multi-Class Condition Suggestion Demo (Educational Use Only)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>⚠️ Educational Notice:</strong> {EDUCATIONAL_DISCLAIMER}
            {SYNTHETIC_DATA_NOTICE} {MEDICAL_ADVICE_WARNING}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load pre-trained model without retraining on every interaction
    try:
        artifact = get_cached_model_artifact(str(config.MODEL_PATH))
    except Exception:
        artifact = None

    metrics = load_evaluation_metrics(artifact)
    render_sidebar(metrics)

    if artifact is None:
        st.error(PREDICTION_FAILURE_ERROR)
        st.warning(
            "The trained model artifact (`models/symptom_model.joblib`) is missing or could not be loaded. "
            "Run `python -m src.train_model` in your terminal or click below to generate the synthetic "
            "dataset and train the model once."
        )
        if st.button("Generate Dataset & Train Model", type="primary"):
            trained_ok = False
            try:
                with st.spinner("Generating synthetic dataset and training Logistic Regression model..."):
                    train_and_evaluate()
                    get_cached_model_artifact.clear()
                trained_ok = True
            except Exception:
                st.error(PREDICTION_FAILURE_ERROR)
            if trained_ok:
                st.success(
                    "Model trained and saved successfully. Reloading application...")
                st.rerun()
        return

    st.subheader("1. Select Your Symptoms")
    st.write(
        "Choose one or more symptoms below and click **Predict**. "
        "No personal information is required or stored."
    )

    st.multiselect(
        label="Symptoms",
        options=ALL_SELECTABLE_SYMPTOMS,
        format_func=format_symptom_name,
        key="selected_symptom_keys",
        on_change=clear_validation_error,
        placeholder="Search or select one or more symptoms...",
    )

    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 4.6])
    predict_clicked = btn_col1.button(
        "Predict", type="primary", width="stretch")
    btn_col2.button(
        "Clear Symptoms",
        on_click=clear_symptom_selection,
        width="stretch",
    )

    if predict_clicked:
        current_selection: List[str] = list(
            st.session_state.get("selected_symptom_keys", []))
        if not current_selection:
            # Validate before reaching the ML model
            st.session_state["validation_error"] = EMPTY_INPUT_ERROR
            st.session_state["last_result"] = None
        else:
            st.session_state["validation_error"] = ""
            st.session_state["last_result"] = predict_conditions(
                selected_symptoms=current_selection,
                model_artifact=artifact,
            )

    if st.session_state.get("validation_error"):
        st.warning(st.session_state["validation_error"])

    last_result: Optional[PredictionResult] = st.session_state.get(
        "last_result")
    if last_result is not None:
        st.divider()
        st.subheader("2. Prediction Results")
        render_prediction_results(last_result)

    st.divider()
    render_model_evaluation_section(metrics)


if __name__ == "__main__":
    main()
