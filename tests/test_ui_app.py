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
        assert len(at.get("progress")) == 0


def test_ui_missing_model_shows_exact_failure_message(monkeypatch, tmp_path):
    """If the model artifact is missing, the UI displays the exact failure message."""
    import src.config as config

    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nonexistent_model.joblib")

    at = AppTest.from_file(APP_FILE, default_timeout=15)
    at.run()
    assert not at.exception

    errors = [e.value for e in at.error]
    assert PREDICTION_FAILURE_ERROR in errors
