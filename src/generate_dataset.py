"""Synthetic dataset generator for HealthTrack AI.

Creates a reproducible, clearly documented synthetic dataset of symptom
combinations mapped to eight common non-emergency educational health conditions.
This data is purely synthetic and is NOT clinically validated.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.config import DATASET_PATH, RANDOM_SEED, ROUTINE_SYMPTOMS

# Symptom probability profiles per condition:
# Each entry maps condition -> {symptom: probability_of_occurrence}
CONDITION_PROFILES: Dict[str, Dict[str, float]] = {
    "Common Cold": {
        "runny_nose": 0.88,
        "sneezing": 0.80,
        "sore_throat": 0.75,
        "nasal_congestion": 0.72,
        "cough": 0.60,
        "fatigue": 0.40,
        "headache": 0.25,
        "fever": 0.15,
        "mucus_production": 0.45,
        "watery_eyes": 0.20,
    },
    "Influenza (Flu)": {
        "fever": 0.90,
        "chills": 0.82,
        "body_aches": 0.88,
        "fatigue": 0.85,
        "cough": 0.70,
        "headache": 0.65,
        "sore_throat": 0.40,
        "runny_nose": 0.25,
        "loss_of_appetite": 0.50,
        "nausea": 0.15,
    },
    "Seasonal Allergies": {
        "sneezing": 0.90,
        "itchy_eyes": 0.88,
        "watery_eyes": 0.85,
        "runny_nose": 0.80,
        "nasal_congestion": 0.65,
        "sore_throat": 0.20,
        "fatigue": 0.25,
        "cough": 0.20,
        "headache": 0.15,
    },
    "Acute Gastroenteritis": {
        "nausea": 0.90,
        "vomiting": 0.82,
        "diarrhea": 0.88,
        "abdominal_cramps": 0.85,
        "loss_of_appetite": 0.72,
        "fever": 0.35,
        "fatigue": 0.55,
        "chills": 0.25,
        "headache": 0.20,
        "mild_dizziness": 0.30,
    },
    "Migraine": {
        "headache": 0.92,
        "throbbing_pain": 0.88,
        "sensitivity_to_light": 0.85,
        "sensitivity_to_sound": 0.78,
        "nausea": 0.65,
        "mild_dizziness": 0.45,
        "fatigue": 0.40,
        "vomiting": 0.25,
        "neck_stiffness": 0.20,
    },
    "Tension Headache": {
        "headache": 0.94,
        "neck_stiffness": 0.82,
        "fatigue": 0.55,
        "mild_dizziness": 0.25,
        "sensitivity_to_light": 0.18,
        "sensitivity_to_sound": 0.15,
        "loss_of_appetite": 0.15,
        "facial_pressure": 0.20,
    },
    "Acute Bronchitis": {
        "cough": 0.95,
        "mucus_production": 0.88,
        "mild_wheezing": 0.75,
        "fatigue": 0.65,
        "sore_throat": 0.45,
        "fever": 0.30,
        "chills": 0.25,
        "body_aches": 0.30,
        "nasal_congestion": 0.25,
    },
    "Sinusitis": {
        "facial_pressure": 0.92,
        "nasal_congestion": 0.88,
        "loss_of_smell": 0.76,
        "headache": 0.72,
        "mucus_production": 0.70,
        "runny_nose": 0.55,
        "cough": 0.35,
        "fatigue": 0.45,
        "fever": 0.25,
        "sore_throat": 0.25,
    },
}


def generate_synthetic_dataset(
    samples_per_condition: int = 120,
    noise_probability: float = 0.03,
    random_seed: int = RANDOM_SEED,
    output_path: Path = DATASET_PATH,
) -> pd.DataFrame:
    """Generate a synthetic symptom-condition dataset and save it as CSV.

    Args:
        samples_per_condition: Number of synthetic cases per condition label.
        noise_probability: Baseline probability of adding a random non-profile symptom.
        random_seed: Reproducible random seed.
        output_path: Destination CSV path.

    Returns:
        DataFrame with columns ['sample_id', 'symptoms', 'condition'].
    """
    rng = np.random.default_rng(random_seed)
    rows: List[Tuple[int, str, str]] = []
    sample_id = 1

    for condition, profile in CONDITION_PROFILES.items():
        # Sort core symptoms by descending probability as fallback
        core_symptoms = [
            sym for sym, _ in sorted(profile.items(), key=lambda x: x[1], reverse=True)
        ]

        for _ in range(samples_per_condition):
            chosen_symptoms: List[str] = []

            for symptom in ROUTINE_SYMPTOMS:
                prob = profile.get(symptom, noise_probability)
                if rng.random() < prob:
                    chosen_symptoms.append(symptom)

            # Guarantee at least 2 symptoms per synthetic case
            if len(chosen_symptoms) < 2:
                for fallback_sym in core_symptoms:
                    if fallback_sym not in chosen_symptoms:
                        chosen_symptoms.append(fallback_sym)
                    if len(chosen_symptoms) >= 2:
                        break

            # Shuffle order within each sample to avoid ordering bias
            rng.shuffle(chosen_symptoms)
            rows.append((sample_id, ";".join(chosen_symptoms), condition))
            sample_id += 1

    df = pd.DataFrame(rows, columns=["sample_id", "symptoms", "condition"])
    # Shuffle dataset rows deterministically
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    df["sample_id"] = range(1, len(df) + 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated_df = generate_synthetic_dataset()
    print(f"Generated {len(generated_df)} synthetic samples across {generated_df['condition'].nunique()} conditions.")
    print(f"Saved dataset to: {DATASET_PATH}")
    print("\nClass distribution:")
    print(generated_df["condition"].value_counts().to_string())
