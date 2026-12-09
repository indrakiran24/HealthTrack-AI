"""Prediction, validation, emergency detection, and CSV export for HealthTrack AI."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import joblib
import numpy as np
import pandas as pd

from src.config import (
    EDUCATIONAL_DISCLAIMER,
    EMPTY_INPUT_ERROR,
    MODEL_PATH,
    PREDICTION_FAILURE_ERROR,
    TOP_K_PREDICTIONS,
    format_symptom_name,
)
from src.preprocessing import (
    detect_emergency_symptoms,
    normalize_symptom,
    split_known_and_unknown_symptoms,
    transform_symptoms,
)


@dataclass
class PredictionResult:
    """Structured outcome of a symptom prediction request."""

    success: bool
    is_emergency: bool = False
    emergency_symptoms: List[str] = field(default_factory=list)
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    selected_symptoms: List[str] = field(default_factory=list)
    known_symptoms_used: List[str] = field(default_factory=list)
    unsupported_symptoms: List[str] = field(default_factory=list)
    error_message: str = ""
    timestamp: str = ""


def load_model_artifact(model_path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Load the saved Joblib model and preprocessing artifact."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")

    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact or "encoder" not in artifact:
        raise ValueError("Invalid model artifact format: missing 'model' or 'encoder'.")

    return artifact


def predict_conditions(
    selected_symptoms: Sequence[str],
    model_artifact: Optional[Dict[str, Any]] = None,
    model_path: Path = MODEL_PATH,
    top_k: int = TOP_K_PREDICTIONS,
) -> PredictionResult:
    """Validate selected symptoms, check red flags, and return top-k ML predictions.

    Args:
        selected_symptoms: List/sequence of selected symptom keys or strings.
        model_artifact: Pre-loaded Joblib artifact dict (loaded from disk if None).
        model_path: Path to the Joblib model artifact when loading from disk.
        top_k: Number of top-ranked conditions to return (default 3).

    Returns:
        PredictionResult containing ranked predictions, emergency status, or error message.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    cleaned_input = [
        normalize_symptom(sym)
        for sym in (selected_symptoms or [])
        if isinstance(sym, str) and normalize_symptom(sym)
    ]
    cleaned_input = list(dict.fromkeys(cleaned_input))

    # 1. Empty-input validation (never reaches the ML model)
    if not cleaned_input:
        return PredictionResult(
            success=False,
            selected_symptoms=[],
            error_message=EMPTY_INPUT_ERROR,
            timestamp=timestamp,
        )

    # 2. Emergency red-flag safeguard (blocks routine model predictions)
    emergency_found = detect_emergency_symptoms(cleaned_input)
    if emergency_found:
        return PredictionResult(
            success=False,
            is_emergency=True,
            emergency_symptoms=emergency_found,
            selected_symptoms=cleaned_input,
            error_message="",
            timestamp=timestamp,
        )

    if top_k < 1:
        return PredictionResult(
            success=False,
            selected_symptoms=cleaned_input,
            error_message=PREDICTION_FAILURE_ERROR,
            timestamp=timestamp,
        )

    # 3. Load artifact and execute predict_proba() safely
    try:
        artifact = model_artifact if model_artifact is not None else load_model_artifact(model_path)
        model = artifact["model"]
        encoder = artifact["encoder"]

        known_symptoms, unsupported_symptoms = split_known_and_unknown_symptoms(
            cleaned_input, encoder.classes_
        )

        # If no recognized routine symptoms remain, cannot generate reliable prediction
        if not known_symptoms:
            return PredictionResult(
                success=False,
                selected_symptoms=cleaned_input,
                unsupported_symptoms=unsupported_symptoms,
                error_message=PREDICTION_FAILURE_ERROR,
                timestamp=timestamp,
            )

        features = transform_symptoms(encoder, [known_symptoms])
        if features.shape[0] != 1 or int(np.sum(features)) == 0:
            return PredictionResult(
                success=False,
                selected_symptoms=cleaned_input,
                unsupported_symptoms=unsupported_symptoms,
                error_message=PREDICTION_FAILURE_ERROR,
                timestamp=timestamp,
            )

        probabilities = model.predict_proba(features)[0]
        classes = list(model.classes_)

        if len(probabilities) == 0 or len(probabilities) != len(classes):
            return PredictionResult(
                success=False,
                selected_symptoms=cleaned_input,
                error_message=PREDICTION_FAILURE_ERROR,
                timestamp=timestamp,
            )

        if not np.all(np.isfinite(probabilities)):
            return PredictionResult(
                success=False,
                selected_symptoms=cleaned_input,
                error_message=PREDICTION_FAILURE_ERROR,
                timestamp=timestamp,
            )

        ranked_pairs = sorted(
            zip(classes, probabilities),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        predictions = [
            {
                "rank": idx + 1,
                "condition": str(condition),
                "confidence": round(float(score), 4),
                "confidence_pct": round(float(score) * 100.0, 1),
            }
            for idx, (condition, score) in enumerate(ranked_pairs)
        ]

        if not predictions:
            return PredictionResult(
                success=False,
                selected_symptoms=cleaned_input,
                error_message=PREDICTION_FAILURE_ERROR,
                timestamp=timestamp,
            )

        return PredictionResult(
            success=True,
            selected_symptoms=cleaned_input,
            known_symptoms_used=known_symptoms,
            unsupported_symptoms=unsupported_symptoms,
            predictions=predictions,
            timestamp=timestamp,
        )

    except Exception:
        return PredictionResult(
            success=False,
            selected_symptoms=cleaned_input,
            error_message=PREDICTION_FAILURE_ERROR,
            timestamp=timestamp,
        )


def build_results_csv(
    selected_symptoms: Sequence[str],
    predictions: Sequence[Dict[str, Any]],
    timestamp: str,
) -> str:
    """Create a downloadable CSV string summarizing prediction results without PII."""
    formatted_symptoms = ", ".join(format_symptom_name(s) for s in selected_symptoms)
    rows = []
    for item in predictions:
        rows.append(
            {
                "timestamp": timestamp,
                "selected_symptoms": formatted_symptoms,
                "rank": item.get("rank", ""),
                "predicted_condition": item.get("condition", ""),
                "confidence_score": item.get("confidence", ""),
                "confidence_percentage": f"{item.get('confidence_pct', 0.0)}%",
                "educational_notice": EDUCATIONAL_DISCLAIMER,
            }
        )

    df = pd.DataFrame(rows)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()
