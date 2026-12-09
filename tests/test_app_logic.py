"""Automated Pytest suite for HealthTrack AI core logic and safety checks."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import (
    EMERGENCY_SYMPTOMS,
    EMPTY_INPUT_ERROR,
    PREDICTION_FAILURE_ERROR,
    RANDOM_SEED,
)
from src.generate_dataset import CONDITION_PROFILES, generate_synthetic_dataset
from src.predict import (
    build_results_csv,
    load_model_artifact,
    predict_conditions,
)
from src.preprocessing import (
    detect_emergency_symptoms,
    fit_symptom_encoder,
    load_dataset,
    parse_symptom_string,
    transform_symptoms,
)
from src.train_model import train_and_evaluate


@pytest.fixture(scope="module")
def trained_environment(tmp_path_factory):
    """Create an isolated temporary dataset, train model, and return artifact + paths."""
    work_dir = tmp_path_factory.mktemp("healthtrack_test")
    dataset_path = work_dir / "symptoms_dataset.csv"
    model_path = work_dir / "symptom_model.joblib"
    metrics_path = work_dir / "model_metrics.json"

    df = generate_synthetic_dataset(
        samples_per_condition=60,
        random_seed=RANDOM_SEED,
        output_path=dataset_path,
    )
    artifact, metrics = train_and_evaluate(
        dataset_path=dataset_path,
        model_path=model_path,
        metrics_path=metrics_path,
        random_seed=RANDOM_SEED,
    )
    return {
        "df": df,
        "dataset_path": dataset_path,
        "model_path": model_path,
        "metrics_path": metrics_path,
        "artifact": artifact,
        "metrics": metrics,
    }


def test_dataset_loading(trained_environment):
    """1. Dataset loads properly with required columns and at least 6 conditions."""
    df = load_dataset(trained_environment["dataset_path"])
    assert not df.empty
    assert {"symptoms", "symptom_list", "condition"}.issubset(df.columns)
    assert df["condition"].nunique() >= 6
    assert df["condition"].nunique() == len(CONDITION_PROFILES)
    assert (df["symptom_list"].map(len) >= 2).all()


def test_data_preprocessing():
    """2. Multi-hot encoding fits on training samples and handles unknown symptoms safely."""
    train_samples = [["fever", "cough"], ["headache", "nausea"]]
    encoder, X_train = fit_symptom_encoder(train_samples)

    assert X_train.shape == (2, 4)
    assert set(encoder.classes_) == {"fever", "cough", "headache", "nausea"}

    X_test = transform_symptoms(encoder, [["fever", "unknown_symptom"]])
    assert X_test.shape == (1, 4)
    assert int(X_test.sum()) == 1


def test_model_training_and_metrics(trained_environment):
    """3. Logistic Regression trains and produces complete evaluation metrics."""
    metrics = trained_environment["metrics"]
    assert metrics["num_classes"] >= 6
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision_weighted"] <= 1.0
    assert 0.0 <= metrics["recall_weighted"] <= 1.0
    assert 0.0 <= metrics["f1_weighted"] <= 1.0
    assert "confusion_matrix" in metrics
    assert len(metrics["confusion_matrix"]) == metrics["num_classes"]


def test_model_saving_and_loading(trained_environment):
    """4. Trained model and encoder save to Joblib and reload cleanly."""
    model_path: Path = trained_environment["model_path"]
    assert model_path.exists()

    loaded = load_model_artifact(model_path)
    assert "model" in loaded
    assert "encoder" in loaded
    assert hasattr(loaded["model"], "predict_proba")
    assert len(loaded["known_symptoms"]) > 0


def test_valid_symptom_prediction_top_three_ordered(trained_environment):
    """5, 6, 7, 8. Valid symptoms return >=3 ordered numeric confidence predictions."""
    result = predict_conditions(
        selected_symptoms=["fever", "chills", "body_aches", "fatigue", "cough"],
        model_artifact=trained_environment["artifact"],
    )
    assert result.success is True
    assert result.is_emergency is False
    assert result.error_message == ""
    assert len(result.predictions) >= 3

    scores = [p["confidence"] for p in result.predictions]
    pcts = [p["confidence_pct"] for p in result.predictions]

    # Valid numeric values in [0, 1] and [0, 100]
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    assert all(isinstance(p, float) and 0.0 <= p <= 100.0 for p in pcts)

    # Strictly ordered from highest to lowest
    assert scores == sorted(scores, reverse=True)
    # Top condition for classic flu profile should be Influenza (Flu)
    assert result.predictions[0]["condition"] == "Influenza (Flu)"


def test_empty_symptom_validation(trained_environment):
    """9. Empty input triggers exact required error message without hitting model."""
    result_empty = predict_conditions(
        selected_symptoms=[],
        model_artifact=trained_environment["artifact"],
    )
    assert result_empty.success is False
    assert result_empty.error_message == EMPTY_INPUT_ERROR
    assert result_empty.predictions == []

    result_whitespace = predict_conditions(
        selected_symptoms=["   ", ""],
        model_artifact=trained_environment["artifact"],
    )
    assert result_whitespace.success is False
    assert result_whitespace.error_message == EMPTY_INPUT_ERROR


def test_unknown_or_unsupported_symptom_handling(trained_environment):
    """10. Only unsupported symptoms fail gracefully; mixed ignores unknown safely."""
    only_unknown = predict_conditions(
        selected_symptoms=["unsupported_xyz_symptom"],
        model_artifact=trained_environment["artifact"],
    )
    assert only_unknown.success is False
    assert only_unknown.error_message == PREDICTION_FAILURE_ERROR
    assert "unsupported_xyz_symptom" in only_unknown.unsupported_symptoms

    mixed = predict_conditions(
        selected_symptoms=["sneezing", "itchy_eyes", "unknown_symptom_123"],
        model_artifact=trained_environment["artifact"],
    )
    assert mixed.success is True
    assert len(mixed.predictions) >= 3
    assert "unknown_symptom_123" in mixed.unsupported_symptoms


def test_prediction_failure_handling(tmp_path):
    """11. Missing, corrupted, or failing model returns exact failure message."""
    missing_model_result = predict_conditions(
        selected_symptoms=["fever", "cough"],
        model_artifact=None,
        model_path=tmp_path / "does_not_exist.joblib",
    )
    assert missing_model_result.success is False
    assert missing_model_result.error_message == PREDICTION_FAILURE_ERROR

    corrupted_path = tmp_path / "corrupted_model.joblib"
    corrupted_path.write_bytes(b"not-a-valid-joblib-pickle-payload")
    corrupted_result = predict_conditions(
        selected_symptoms=["fever", "cough"],
        model_artifact=None,
        model_path=corrupted_path,
    )
    assert corrupted_result.success is False
    assert corrupted_result.error_message == PREDICTION_FAILURE_ERROR

    broken_model = MagicMock()
    broken_model.predict_proba.side_effect = RuntimeError("Simulated inference failure")
    broken_encoder = MagicMock()
    broken_encoder.classes_ = ["fever", "cough"]

    broken_artifact = {"model": broken_model, "encoder": broken_encoder}
    failure_result = predict_conditions(
        selected_symptoms=["fever"],
        model_artifact=broken_artifact,
    )
    assert failure_result.success is False
    assert failure_result.error_message == PREDICTION_FAILURE_ERROR


def test_fewer_than_three_classes_handled_gracefully():
    """Models with fewer than 3 classes return available ranked predictions cleanly."""
    train_samples = [["fever", "chills"], ["sneezing", "itchy_eyes"], ["fever", "fatigue"], ["sneezing", "runny_nose"]]
    y = ["Condition A", "Condition B", "Condition A", "Condition B"]
    encoder, X_train = fit_symptom_encoder(train_samples)
    model = LogisticRegression(random_state=RANDOM_SEED)
    model.fit(X_train, y)

    artifact = {"model": model, "encoder": encoder}
    result = predict_conditions(["fever", "chills"], model_artifact=artifact, top_k=3)
    assert result.success is True
    assert len(result.predictions) == 2
    assert result.predictions[0]["confidence"] >= result.predictions[1]["confidence"]


def test_preprocessing_during_prediction_matches_training(trained_environment):
    """10. Inference normalization and multi-hot encoding match training pipeline exactly."""
    artifact = trained_environment["artifact"]
    encoder = artifact["encoder"]

    raw_string = "Fever; body aches; sore-throat; Fever"
    parsed_train_style = parse_symptom_string(raw_string)
    X_train_style = transform_symptoms(encoder, [parsed_train_style])

    raw_ui_inputs = ["Fever", "body aches", "sore-throat", "fever"]
    result = predict_conditions(selected_symptoms=raw_ui_inputs, model_artifact=artifact)
    assert result.success is True
    assert result.known_symptoms_used == parsed_train_style

    expected_probs = artifact["model"].predict_proba(X_train_style)[0]
    expected_top = sorted(
        zip(artifact["model"].classes_, expected_probs),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:3]
    assert [p["condition"] for p in result.predictions] == [str(c) for c, _ in expected_top]


def test_clean_startup_from_project_root():
    """12. Fresh Python process imports app and predicts from saved artifact cleanly."""
    project_root = Path(__file__).resolve().parent.parent
    code = (
        "from src.predict import predict_conditions; "
        "res = predict_conditions(['fever', 'cough', 'chills']); "
        "assert res.success and len(res.predictions) >= 3"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_emergency_symptom_handling(trained_environment):
    """12. Emergency symptoms (alone and combined) suppress routine predictions."""
    for emergency_sym in EMERGENCY_SYMPTOMS:
        assert detect_emergency_symptoms([emergency_sym]) == [emergency_sym]

        solo_result = predict_conditions(
            selected_symptoms=[emergency_sym],
            model_artifact=trained_environment["artifact"],
        )
        assert solo_result.success is False
        assert solo_result.is_emergency is True
        assert emergency_sym in solo_result.emergency_symptoms
        assert solo_result.predictions == []

        combined_result = predict_conditions(
            selected_symptoms=[emergency_sym, "cough", "fever"],
            model_artifact=trained_environment["artifact"],
        )
        assert combined_result.success is False
        assert combined_result.is_emergency is True
        assert emergency_sym in combined_result.emergency_symptoms
        assert combined_result.predictions == []


def test_predictions_come_directly_from_saved_model(trained_environment):
    """13b. Predictions match direct predict_proba() output from saved Joblib file."""
    model_path = trained_environment["model_path"]
    artifact = load_model_artifact(model_path)
    symptoms = ["cough", "mucus_production", "mild_wheezing"]

    result = predict_conditions(
        selected_symptoms=symptoms,
        model_artifact=None,
        model_path=model_path,
    )
    assert result.success is True

    X = transform_symptoms(artifact["encoder"], [symptoms])
    probs = artifact["model"].predict_proba(X)[0]
    expected_top_idx = int(probs.argmax())
    expected_top_condition = str(artifact["model"].classes_[expected_top_idx])
    expected_top_score = round(float(probs[expected_top_idx]), 4)

    assert result.predictions[0]["condition"] == expected_top_condition
    assert result.predictions[0]["confidence"] == expected_top_score
    assert sum(p["confidence"] for p in result.predictions) <= 1.0001


def test_csv_result_generation(trained_environment):
    """13. Downloadable CSV contains symptoms, conditions, confidence scores, and timestamp."""
    result = predict_conditions(
        selected_symptoms=["headache", "throbbing_pain", "sensitivity_to_light"],
        model_artifact=trained_environment["artifact"],
    )
    assert result.success is True

    csv_text = build_results_csv(
        selected_symptoms=result.selected_symptoms,
        predictions=result.predictions,
        timestamp=result.timestamp,
    )
    assert isinstance(csv_text, str)
    assert len(csv_text) > 0

    parsed = pd.read_csv(pd.io.common.StringIO(csv_text))
    assert len(parsed) == len(result.predictions)
    expected_cols = {
        "timestamp",
        "selected_symptoms",
        "rank",
        "predicted_condition",
        "confidence_score",
        "confidence_percentage",
        "educational_notice",
    }
    assert set(parsed.columns) == expected_cols
    assert (parsed["timestamp"] == result.timestamp).all()
    assert parsed["predicted_condition"].tolist() == [p["condition"] for p in result.predictions]
    assert parsed["confidence_score"].tolist() == [p["confidence"] for p in result.predictions]
