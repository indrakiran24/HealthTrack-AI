"""Model training and evaluation pipeline for HealthTrack AI.

Trains a multi-class Logistic Regression classifier on multi-hot encoded
symptom vectors, evaluates performance on a held-out stratified test split,
and persists both the trained model and preprocessing encoder with Joblib.
"""

import json
from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    TEST_SIZE,
)
from src.generate_dataset import generate_synthetic_dataset
from src.preprocessing import fit_symptom_encoder, load_dataset, transform_symptoms


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    test_size: float = TEST_SIZE,
    random_seed: int = RANDOM_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train Logistic Regression model, evaluate on test split, and save artifacts.

    Returns:
        Tuple of (saved_artifact_dict, evaluation_metrics_dict).
    """
    if not Path(dataset_path).exists():
        generate_synthetic_dataset(random_seed=random_seed, output_path=Path(dataset_path))

    df = load_dataset(dataset_path)
    X_raw = df["symptom_list"].tolist()
    y = df["condition"].tolist()

    # Split BEFORE fitting encoder to prevent any data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )

    encoder, X_train = fit_symptom_encoder(X_train_raw)
    X_test = transform_symptoms(encoder, X_test_raw)

    model = LogisticRegression(
        max_iter=1000,
        random_state=random_seed,
        C=1.0,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    class_labels = list(model.classes_)
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)

    metrics: Dict[str, Any] = {
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train_raw)),
        "test_size": int(len(X_test_raw)),
        "num_features": int(len(encoder.classes_)),
        "num_classes": int(len(class_labels)),
        "random_seed": int(random_seed),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "class_labels": class_labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
        "note": (
            "Metrics are computed on a held-out split of synthetic data and do not "
            "represent clinical accuracy on real patients."
        ),
    }

    artifact: Dict[str, Any] = {
        "model": model,
        "encoder": encoder,
        "classes": class_labels,
        "known_symptoms": list(encoder.classes_),
        "random_seed": random_seed,
        "metrics": metrics,
    }

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_file)

    metrics_file = Path(metrics_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return artifact, metrics


if __name__ == "__main__":
    _, eval_metrics = train_and_evaluate()
    print("=== HealthTrack AI Model Training Complete ===")
    print(f"Dataset size   : {eval_metrics['dataset_size']} samples")
    print(f"Train / Test   : {eval_metrics['train_size']} / {eval_metrics['test_size']}")
    print(f"Features       : {eval_metrics['num_features']} symptoms")
    print(f"Classes        : {eval_metrics['num_classes']} conditions")
    print(f"Accuracy       : {eval_metrics['accuracy']:.4f}")
    print(f"Precision (wt) : {eval_metrics['precision_weighted']:.4f}")
    print(f"Recall (wt)    : {eval_metrics['recall_weighted']:.4f}")
    print(f"F1-score (wt)  : {eval_metrics['f1_weighted']:.4f}")
    print(f"Model saved to : {MODEL_PATH}")
    print(f"Metrics saved  : {METRICS_PATH}")
