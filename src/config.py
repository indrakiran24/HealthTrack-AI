"""Central configuration, constants, and safety messages for HealthTrack AI."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_PATH = DATA_DIR / "symptoms_dataset.csv"
MODEL_PATH = MODELS_DIR / "symptom_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# Reproducibility & model configuration
RANDOM_SEED = 42
TEST_SIZE = 0.2
TOP_K_PREDICTIONS = 3

# Exact required UI & error messages
EMPTY_INPUT_ERROR = "Please enter at least one symptom"
PREDICTION_FAILURE_ERROR = "Unable to predict conditions at this time"

# Safety disclaimer text
EDUCATIONAL_DISCLAIMER = (
    "This application is for educational purposes only and is not a medical diagnosis."
)
SYNTHETIC_DATA_NOTICE = (
    "The underlying dataset is synthetically generated and has not been clinically validated. "
    "Displayed confidence scores are model-generated estimates, not medically validated probabilities."
)
MEDICAL_ADVICE_WARNING = (
    "Never rely on this tool to diagnose, treat, or rule out any medical condition. "
    "Always consult a qualified healthcare professional for medical advice or health concerns."
)
EMERGENCY_WARNING_MESSAGE = (
    "URGENT CARE WARNING: You selected one or more potentially serious emergency symptoms. "
    "Do not use this educational tool for emergency assessment. Please seek immediate medical "
    "attention or contact your local emergency services (e.g., call 911) right away."
)

# Routine symptoms supported by the ML model (normalized snake_case keys)
ROUTINE_SYMPTOMS = [
    "fever",
    "cough",
    "sore_throat",
    "runny_nose",
    "nasal_congestion",
    "sneezing",
    "itchy_eyes",
    "watery_eyes",
    "fatigue",
    "body_aches",
    "chills",
    "headache",
    "throbbing_pain",
    "nausea",
    "vomiting",
    "diarrhea",
    "abdominal_cramps",
    "loss_of_appetite",
    "sensitivity_to_light",
    "sensitivity_to_sound",
    "facial_pressure",
    "loss_of_smell",
    "mucus_production",
    "mild_wheezing",
    "neck_stiffness",
    "mild_dizziness",
]

# Emergency red-flag symptoms (trigger urgent warning; never passed to routine predictions)
EMERGENCY_SYMPTOMS = [
    "chest_pain",
    "severe_breathing_difficulty",
    "sudden_weakness",
    "loss_of_consciousness",
]

ALL_SELECTABLE_SYMPTOMS = ROUTINE_SYMPTOMS + EMERGENCY_SYMPTOMS

# Human-readable labels for display in the Streamlit UI
SYMPTOM_LABELS = {
    "fever": "Fever",
    "cough": "Cough",
    "sore_throat": "Sore Throat",
    "runny_nose": "Runny Nose",
    "nasal_congestion": "Nasal Congestion",
    "sneezing": "Sneezing",
    "itchy_eyes": "Itchy Eyes",
    "watery_eyes": "Watery Eyes",
    "fatigue": "Fatigue / Tiredness",
    "body_aches": "Body / Muscle Aches",
    "chills": "Chills",
    "headache": "Headache",
    "throbbing_pain": "Throbbing Head Pain",
    "nausea": "Nausea",
    "vomiting": "Vomiting",
    "diarrhea": "Diarrhea",
    "abdominal_cramps": "Abdominal Cramps",
    "loss_of_appetite": "Loss of Appetite",
    "sensitivity_to_light": "Sensitivity to Light",
    "sensitivity_to_sound": "Sensitivity to Sound",
    "facial_pressure": "Facial / Sinus Pressure",
    "loss_of_smell": "Reduced Sense of Smell",
    "mucus_production": "Mucus / Phlegm Production",
    "mild_wheezing": "Mild Wheezing",
    "neck_stiffness": "Neck / Shoulder Stiffness",
    "mild_dizziness": "Mild Dizziness",
    "chest_pain": "Chest Pain (Emergency Red Flag)",
    "severe_breathing_difficulty": "Severe Breathing Difficulty (Emergency Red Flag)",
    "sudden_weakness": "Sudden Weakness or Numbness (Emergency Red Flag)",
    "loss_of_consciousness": "Loss of Consciousness / Fainting (Emergency Red Flag)",
}


def format_symptom_name(symptom_key: str) -> str:
    """Return a clean human-readable label for a symptom key."""
    if symptom_key in SYMPTOM_LABELS:
        return SYMPTOM_LABELS[symptom_key]
    return symptom_key.replace("_", " ").strip().title()
