"""End-to-end Streamlit UI integration tests for HealthTrack AI."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from src.config import (
    EDUCATIONAL_DISCLAIMER,
    EMERGENCY_SYMPTOMS,
    EMPTY_INPUT_ERROR,
    PREDICTION_FAILURE_ERROR,
)

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def test_ui_disclaimers_and_empty_submission():
    """Disclaimers are visible and empty submission renders exact required warning."""
    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert EDUCATIONAL_DISCLAIMER in markdown_text
    assert "synthetically generated" in markdown_text

    predict_btn = [b for b in at.button if b.label == "Predict"][0]
    predict_btn.click().run()
    assert not at.exception

    warnings = [w.value for w in at.warning]
    assert EMPTY_INPUT_ERROR in warnings

    # Selecting a symptom clears the prior empty-input warning
    at.multiselect[0].select("fever").run()
    assert EMPTY_INPUT_ERROR not in [w.value for w in at.warning]


def test_ui_valid_prediction_and_clear_workflow():
    """Selecting valid symptoms displays top-3 predictions and Clear resets state."""
    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    at.multiselect[0].select("fever").select("chills").select("body_aches").select("fatigue")
    predict_btn = [b for b in at.button if b.label == "Predict"][0]
    predict_btn.click().run()
    assert not at.exception

    # Verify ranked cards and progress bars appear
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "#1" in markdown_text
    assert "#2" in markdown_text
    assert "#3" in markdown_text
    assert "Influenza (Flu)" in markdown_text
    assert len(at.get("progress")) == 3

    # Verify download button exists
    download_buttons = at.get("download_button")
    assert len(download_buttons) == 1

    # Click Clear Symptoms and verify reset
    clear_btn = [b for b in at.button if b.label == "Clear Symptoms"][0]
    clear_btn.click().run()
    assert not at.exception
    assert at.multiselect[0].value == []
    assert len(at.get("progress")) == 0


def test_ui_emergency_symptom_blocks_routine_predictions():
    """All configured emergency symptoms trigger urgent warning and hide ML cards."""
    for emergency_sym in EMERGENCY_SYMPTOMS:
        at = AppTest.from_file(APP_FILE, default_timeout=15)
        at.run()

        at.multiselect[0].select(emergency_sym)
        predict_btn = [b for b in at.button if b.label == "Predict"][0]
        predict_btn.click().run()
        assert not at.exception

        markdown_text = "\n".join(m.value for m in at.markdown)
        assert "Immediate Medical Attention Recommended" in markdown_text
        assert (
            "URGENT CARE WARNING: You selected one or more potentially serious emergency symptoms. "
            "Do not use this educational tool for emergency assessment. Please seek immediate medical "
            "attention or contact your local emergency services right away."
            in markdown_text
        )
        assert "911" not in markdown_text
        assert len(at.get("progress")) == 0


def test_ui_missing_or_corrupted_model_shows_exact_failure_message(monkeypatch, tmp_path):
    """Missing or corrupted model files fail cleanly without tracebacks and offer recovery."""
    import src.config as config

    # Case 1: Missing model file
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nonexistent_model.joblib")
    at_missing = AppTest.from_file(APP_FILE, default_timeout=15)
    at_missing.run()
    assert not at_missing.exception
    assert PREDICTION_FAILURE_ERROR in [e.value for e in at_missing.error]
    assert EDUCATIONAL_DISCLAIMER in [i.value for i in at_missing.info]
    assert any(b.label == "Generate Dataset & Train Model" for b in at_missing.button)

    # Case 2: Corrupted model file + corrupted metrics JSON
    corrupted_model = tmp_path / "corrupted_model.joblib"
    corrupted_model.write_bytes(b"corrupted-binary-payload")
    corrupted_metrics = tmp_path / "corrupted_metrics.json"
    corrupted_metrics.write_text("{invalid json", encoding="utf-8")

    monkeypatch.setattr(config, "MODEL_PATH", corrupted_model)
    monkeypatch.setattr(config, "METRICS_PATH", corrupted_metrics)
    at_corrupted = AppTest.from_file(APP_FILE, default_timeout=15)
    at_corrupted.run()
    assert not at_corrupted.exception
    assert PREDICTION_FAILURE_ERROR in [e.value for e in at_corrupted.error]
    assert EDUCATIONAL_DISCLAIMER in [i.value for i in at_corrupted.info]
    assert any(b.label == "Generate Dataset & Train Model" for b in at_corrupted.button)
    all_text = "\n".join(
        [e.value for e in at_corrupted.error]
        + [w.value for w in at_corrupted.warning]
        + [m.value for m in at_corrupted.markdown]
    )
    assert "Traceback" not in all_text


def test_ui_missing_or_corrupted_metrics_with_valid_model(monkeypatch, tmp_path):
    """Missing or corrupted metrics JSON shows fallback notice while app stays usable."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    import src.config as config
    from src.preprocessing import fit_symptom_encoder

    encoder, X = fit_symptom_encoder(
        [["fever", "chills"], ["sneezing", "itchy_eyes"], ["headache", "nausea"]]
    )
    model = LogisticRegression(random_state=42)
    model.fit(X, ["Influenza (Flu)", "Seasonal Allergies", "Migraine"])

    valid_model_path = tmp_path / "valid_no_metrics.joblib"
    joblib.dump({"model": model, "encoder": encoder, "classes": list(model.classes_)}, valid_model_path)
    monkeypatch.setattr(config, "MODEL_PATH", valid_model_path)

    # Case 1: Missing metrics JSON
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing_metrics.json")
    at_missing_metrics = AppTest.from_file(APP_FILE, default_timeout=15)
    at_missing_metrics.run()
    assert not at_missing_metrics.exception
    assert (
        "Evaluation metrics are not available yet. Train the model to view metrics."
        in [i.value for i in at_missing_metrics.info]
    )

    # Case 2: Corrupted metrics JSON — UI still predicts normally
    corrupted_metrics = tmp_path / "corrupted_metrics.json"
    corrupted_metrics.write_text("{invalid json", encoding="utf-8")
    monkeypatch.setattr(config, "METRICS_PATH", corrupted_metrics)

    at_corrupted_metrics = AppTest.from_file(APP_FILE, default_timeout=15)
    at_corrupted_metrics.run()
    assert not at_corrupted_metrics.exception
    assert (
        "Evaluation metrics are not available yet. Train the model to view metrics."
        in [i.value for i in at_corrupted_metrics.info]
    )

    at_corrupted_metrics.multiselect[0].select("fever")
    predict_btn = [b for b in at_corrupted_metrics.button if b.label == "Predict"][0]
    predict_btn.click().run()
    assert not at_corrupted_metrics.exception
    assert len(at_corrupted_metrics.get("progress")) == 3


def test_ui_fewer_than_three_classes(monkeypatch, tmp_path):
    """UI handles models with fewer than 3 classes cleanly without hardcoding Top 3."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    import src.config as config
    from src.preprocessing import fit_symptom_encoder

    encoder, X = fit_symptom_encoder([["fever", "chills"], ["sneezing", "itchy_eyes"]])
    model = LogisticRegression(random_state=42)
    model.fit(X, ["Class A", "Class B"])

    two_class_path = tmp_path / "two_class.joblib"
    joblib.dump({"model": model, "encoder": encoder, "classes": list(model.classes_)}, two_class_path)

    monkeypatch.setattr(config, "MODEL_PATH", two_class_path)
    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    at.multiselect[0].select("fever")
    predict_btn = [b for b in at.button if b.label == "Predict"][0]
    predict_btn.click().run()
    assert not at.exception

    subheaders = "\n".join(s.value for s in at.subheader)
    assert "Top 2 Suggested Conditions" in subheaders
    assert len(at.get("progress")) == 2
