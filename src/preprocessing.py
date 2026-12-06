"""Data loading and multi-hot preprocessing utilities for HealthTrack AI."""

from pathlib import Path
from typing import Iterable, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import DATASET_PATH, EMERGENCY_SYMPTOMS


def normalize_symptom(symptom: str) -> str:
    """Normalize a symptom name into lowercase snake_case."""
    return symptom.strip().lower().replace(" ", "_").replace("-", "_")


def parse_symptom_string(symptom_str: str) -> List[str]:
    """Parse a delimited symptom string (semicolon or comma) into normalized keys."""
    if not isinstance(symptom_str, str) or not symptom_str.strip():
        return []
    separator = ";" if ";" in symptom_str else ","
    raw_items = [item.strip() for item in symptom_str.split(separator)]
    normalized = [normalize_symptom(item) for item in raw_items if item]
    # Preserve order while removing duplicates
    return list(dict.fromkeys(normalized))


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the synthetic symptom dataset and validate required columns.

    Args:
        dataset_path: Path to the CSV dataset.

    Returns:
        Validated DataFrame containing 'symptoms', 'symptom_list', and 'condition'.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path)
    required_cols = {"symptoms", "condition"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["symptoms", "condition"]).copy()
    df["condition"] = df["condition"].astype(str).str.strip()
    df["symptom_list"] = df["symptoms"].apply(parse_symptom_string)
    df = df[df["symptom_list"].map(len) > 0].reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset contains no valid rows after cleaning.")

    return df


def fit_symptom_encoder(
    train_symptom_lists: Iterable[List[str]],
) -> Tuple[MultiLabelBinarizer, np.ndarray]:
    """Fit a MultiLabelBinarizer strictly on training symptom lists.

    Args:
        train_symptom_lists: Iterable of symptom lists from the training split.

    Returns:
        Tuple of (fitted MultiLabelBinarizer, binary multi-hot feature matrix).
    """
    encoder = MultiLabelBinarizer()
    X_train = encoder.fit_transform(list(train_symptom_lists))
    return encoder, X_train


def transform_symptoms(
    encoder: MultiLabelBinarizer,
    symptom_lists: Iterable[List[str]],
) -> np.ndarray:
    """Transform symptom lists into multi-hot vectors using a fitted encoder.

    Unknown symptoms not present in ``encoder.classes_`` are safely filtered out
    so inference never crashes on unsupported inputs.
    """
    known = set(encoder.classes_)
    filtered = [
        [normalize_symptom(sym) for sym in syms if normalize_symptom(sym) in known]
        for syms in symptom_lists
    ]
    return encoder.transform(filtered)


def split_known_and_unknown_symptoms(
    selected_symptoms: Iterable[str],
    known_symptoms: Iterable[str],
) -> Tuple[List[str], List[str]]:
    """Separate normalized input symptoms into known vs unsupported symptoms."""
    known_set = set(known_symptoms)
    known: List[str] = []
    unknown: List[str] = []

    for sym in selected_symptoms:
        norm = normalize_symptom(sym)
        if not norm:
            continue
        if norm in known_set:
            if norm not in known:
                known.append(norm)
        else:
            if norm not in unknown:
                unknown.append(norm)

    return known, unknown


def detect_emergency_symptoms(selected_symptoms: Iterable[str]) -> List[str]:
    """Return any emergency red-flag symptoms found in the user's selection."""
    emergency_set = set(EMERGENCY_SYMPTOMS)
    detected: List[str] = []
    for sym in selected_symptoms:
        norm = normalize_symptom(sym)
        if norm in emergency_set and norm not in detected:
            detected.append(norm)
    return detected
