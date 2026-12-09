# HealthTrack AI  Machine Learning Symptom Checker

> **Educational Disclaimer:** This application is for educational purposes only and is not a medical diagnosis. The underlying dataset is synthetically generated and has not been clinically validated. Always seek professional medical advice for health concerns.

---

## 1. Project Title and Overview

**HealthTrack AI** is a clean, modular, end-to-end machine learning web application built with Python, Scikit-learn, and Streamlit. Given a user's selected symptoms, it encodes the input into a numerical multi-hot vector, runs a pre-trained multi-class Logistic Regression model, and displays the **top three** potential health-condition suggestions with confidence estimates and visual progress bars.

It also enforces strict input validation, emergency red-flag symptom detection, graceful failure handling, zero collection of personally identifiable information (PII), and one-click CSV result downloads.

---

## 2. Problem Statement

Beginners learning applied machine learning often struggle to bridge the gap between training a model in a notebook and deploying a safe, testable, user-facing application. At the same time, health-related ML demonstrations require strict safety boundaries so educational prototypes are never mistaken for clinical diagnostic tools.

HealthTrack AI addresses both goals by implementing a transparent, explainable ML pipeline paired with a healthcare-themed Streamlit interface and explicit safety safeguards.

---

## 3. Project Objectives

- Build a reproducible synthetic symptom-condition dataset across 8 distinct conditions.
- Prevent data leakage by splitting training and testing sets before fitting the feature encoder.
- Train and evaluate a multi-class **Logistic Regression** model using **multi-hot encoding**.
- Persist the trained model and encoder using **Joblib** so the web app loads them once without retraining on every interaction.
- Provide a clean Streamlit interface with input validation, emergency red-flag warnings, top-3 ranked predictions, and CSV export.
- Verify correctness, edge cases, and safety rules using an automated **Pytest** suite.

---

## 4. Features

- **Multi-Symptom Selection UI:** Clean, searchable multiselect input with a one-click **Clear Symptoms** button.
- **Empty-Input Validation:** Blocks empty submissions before reaching the model and displays `"Please enter at least one symptom"`.
- **Pre-Trained ML Inference:** Loads `models/symptom_model.joblib` at startup and ranks the top 3 conditions via `predict_proba()`.
- **Confidence Visualization:** Displays ranked condition cards with percentage labels and progress bars, accompanied by a clear explanation that scores are non-clinical estimates.
- **Emergency Red-Flag Safeguard:** Detects serious symptoms (`Chest Pain`, `Severe Breathing Difficulty`, `Sudden Weakness`, `Loss of Consciousness`), displays an urgent-care warning, and suppresses routine model predictions.
- **Graceful Failure Handling:** Displays `"Unable to predict conditions at this time"` if the model cannot load or predictions cannot be generated.
- **CSV Export:** Lets users download selected symptoms, predicted conditions, confidence scores, and timestamp without creating an account or storing PII.
- **Model Evaluation Panel:** Displays accuracy, weighted precision, recall, F1-score, and the test confusion matrix inside the app.

---

## 5. Technologies Used

- **Python 3.10+** — Core language
- **Streamlit** — Interactive web interface
- **Pandas & NumPy** — Dataset handling and numerical operations
- **Scikit-learn** — `MultiLabelBinarizer`, `train_test_split`, `LogisticRegression`, classification metrics
- **Joblib** — Model and preprocessing artifact serialization
- **Pytest** — Unit and Streamlit UI integration testing

---

## 6. Project Folder Structure

```text
Health Tracker Ai/
│
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── SUBMISSION_CHECKLIST.md             # Assessment verification checklist
├── .gitignore                          # Git exclusions (.venv, __pycache__, etc.)
├── .streamlit/
│   └── config.toml                     # Light healthcare theme & telemetry disabled
│
├── data/
│   └── symptoms_dataset.csv            # Synthetic dataset (960 cases, 8 conditions)
│
├── models/
│   ├── symptom_model.joblib            # Saved LogisticRegression + MultiLabelBinarizer
│   └── model_metrics.json              # Held-out test evaluation metrics
│
├── docs/
│   ├── TECHNICAL_EXPLANATION.md        # Beginner-friendly ML concepts guide
│   └── DEMO_SCRIPT_AND_CHECKLIST.md    # Narrated demo + code walkthrough script
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, constants, symptom lists, safety texts
│   ├── generate_dataset.py             # Reproducible synthetic dataset generator
│   ├── preprocessing.py                # Dataset loader, multi-hot encoder, red-flag checks
│   ├── train_model.py                  # Training, evaluation, and Joblib persistence
│   └── predict.py                      # Prediction pipeline, validation, CSV builder
│
└── tests/
    ├── __init__.py
    ├── test_app_logic.py               # Unit tests for dataset, ML, safety, CSV
    └── test_ui_app.py                  # Streamlit AppTest UI integration tests
```

> **Note on structure:** `src/config.py`, `src/generate_dataset.py`, `models/model_metrics.json`, `tests/test_ui_app.py`, and `docs/` extend the baseline layout to keep constants centralized, separate synthetic data generation cleanly, and add automated UI verification.

---

## 7. Dataset Description

- **File:** [`data/symptoms_dataset.csv`](data/symptoms_dataset.csv)
- **Size:** 960 synthetic patient-case rows (120 balanced cases per condition)
- **Features:** Combinations of 26 routine symptoms (e.g., `fever`, `cough`, `runny_nose`, `throbbing_pain`, `facial_pressure`, `nausea`) stored as semicolon-separated strings
- **Target Labels (8 conditions):**
  1. `Common Cold`
  2. `Influenza (Flu)`
  3. `Seasonal Allergies`
  4. `Acute Gastroenteritis`
  5. `Migraine`
  6. `Tension Headache`
  7. `Acute Bronchitis`
  8. `Sinusitis`
- **Generation Method:** [`src/generate_dataset.py`](src/generate_dataset.py) samples symptoms per condition using probabilistic symptom profiles plus baseline noise (`0.03`) with fixed seed `42`, ensuring realistic symptom overlap across conditions. Because cases are drawn independently from narrow per-condition profiles, the 960 rows contain **762 unique `(symptom_set, condition)` combinations** (198 duplicate symptom sets).
- **Limitation:** The dataset is synthetic and **not** derived from real medical records or clinical studies.

---

## 8. Machine Learning Algorithm Explanation

HealthTrack AI uses **Multi-Class Logistic Regression** (`sklearn.linear_model.LogisticRegression`):

- For each of the 8 conditions, the classifier learns a linear weight per symptom feature plus an intercept.
- Given a multi-hot symptom vector, it computes class scores and converts them via the **softmax** function inside `predict_proba()` into normalized scores summing to `1.0`.
- Logistic Regression was chosen because it is fast, transparent, well-suited for binary multi-hot tabular features, and easy to explain in technical evaluations.

---

## 9. Data Preprocessing Explanation

Implemented in [`src/preprocessing.py`](src/preprocessing.py):

1. **Normalization & Parsing:** Symptom strings are split, trimmed, lowercased into `snake_case`, and deduplicated.
2. **Multi-Hot Encoding (`MultiLabelBinarizer`):** Converts each sample's list of symptoms into a fixed-length binary vector of `0`s and `1`s (one column per known symptom).
3. **Leakage Prevention:** `MultiLabelBinarizer` is fitted **strictly on the training split** (`X_train_raw`) after `train_test_split`, then applied to `X_test_raw` and live user inputs.
4. **Unsupported Symptom Safety:** Any unrecognized symptom string outside `encoder.classes_` is filtered cleanly without crashing.

---

## 10. Model Training and Evaluation Process

Implemented in [`src/train_model.py`](src/train_model.py):

1. Loads `data/symptoms_dataset.csv` (or generates it if missing).
2. Splits data 80% train (768 rows) / 20% test (192 rows) using `stratify=y` and `random_state=42`.
3. Fits `MultiLabelBinarizer` on training data and trains `LogisticRegression(max_iter=1000, random_state=42)`.
4. Evaluates on the held-out test set using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
5. Saves `{"model", "encoder", "classes", "known_symptoms", "random_seed", "metrics"}` to `models/symptom_model.joblib` and saves metrics to `models/model_metrics.json`.

**Observed Test-Set Results (Synthetic Split):**

- **Accuracy:** `0.9531` (95.31%) — `0.9385` on the 130 strictly unseen symptom combinations and `0.9839` on the 62 test rows whose symptom set also appeared in training
- **Precision (Weighted):** `0.9565`
- **Recall (Weighted):** `0.9531`
- **F1-Score (Weighted):** `0.9519`

> _Reminder:_ High accuracy on this synthetic split reflects strong separability of the generated symptom profiles plus 32.3% exact symptom-set overlap between train and test rows, and does **not** represent clinical diagnostic accuracy on real patients.

---

## 11. How Predictions Are Generated

Implemented in [`src/predict.py`](src/predict.py):

1. **Empty Check:** Rejects empty selections immediately with `"Please enter at least one symptom"`.
2. **Emergency Check:** Checks for red-flag symptoms (`chest_pain`, `severe_breathing_difficulty`, `sudden_weakness`, `loss_of_consciousness`). If any are present, triggers the urgent-care warning and skips routine prediction.
3. **Encoding & `predict_proba()`:** Transforms known symptoms into a multi-hot row vector and calls `model.predict_proba(features)[0]`.
4. **Ranking:** Pairs each condition label with its probability score, sorts descending, and returns the **top 3** conditions.
5. **Failure Fallback:** Returns `"Unable to predict conditions at this time"` if the model is missing, fails during inference, or receives only unsupported symptoms.

---

## 12. Installation Instructions

Run all commands from the project root directory:

```bash
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate the virtual environment
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# (If PowerShell blocks script execution, run: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
# On macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 13. How to Generate the Dataset

To regenerate the 960-row synthetic dataset (`data/symptoms_dataset.csv`):

```bash
python -m src.generate_dataset
```

---

## 14. How to Train the Model

To train the Logistic Regression classifier, evaluate on the stratified 20% test split, and save `models/symptom_model.joblib` and `models/model_metrics.json`:

```bash
python -m src.train_model
```

---

## 15. How to Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).

---

## 16. How to Execute Automated Tests

Run the full Pytest unit and Streamlit UI integration test suite:

```bash
pytest -v
```

---

## 17. Example Symptom Input and Sample Output

- **Sample Input:** `Fever`, `Chills`, `Body / Muscle Aches`, `Fatigue / Tiredness`, `Cough`
- **Sample Output (top 3 model-generated estimates):**
  1. `Influenza (Flu)` — `95.2%` (`0.9522`)
  2. `Acute Bronchitis` — `4.1%` (`0.0411`)
  3. `Acute Gastroenteritis` — `0.2%` (`0.0024`)
- **Validation & Safety Checks:**
  - Submitting with no symptoms displays: `Please enter at least one symptom`
  - Missing/corrupted model or unsupported-only symptoms display: `Unable to predict conditions at this time`
  - Selecting an emergency symptom (e.g., `Chest Pain`) triggers an urgent-care warning and suppresses routine model predictions.
  - Clicking **Download Results as CSV** exports `healthtrack_ai_results.csv` with timestamp, selected symptoms, rank, predicted conditions, confidence scores, and educational notice.

---

## 18. Limitations and Safety Disclaimer

- **Educational Purpose Only:** This application is for educational purposes only and is not a medical diagnosis.
- **Synthetic Data:** Generated probabilistically; not clinically validated and cannot capture patient history, age, vitals, lab results, or symptom severity/duration.
- **Un-Calibrated Scores:** Confidence percentages are relative Logistic Regression softmax outputs (`predict_proba()`) on synthetic patterns—not calibrated clinical probabilities.
- **Medical Advice:** Never use this tool to diagnose, treat, or rule out a disease. Always consult a qualified healthcare professional, and seek immediate emergency care for serious symptoms.
- **Privacy:** No accounts, personal data, or external API calls are used.

---

## 19. Future Improvements

- Add symptom severity and duration weighting (without collecting PII).
- Support probability calibration curves (`CalibratedClassifierCV`) and cross-validation reporting.
- Add multi-language symptom labels and accessibility enhancements.
- Explore clinician-curated public benchmark datasets (with proper licensing and validation) for research comparisons.

---

## 20. AI Tools Usage

> _Note for evaluator / submission review: Update this disclosure if you make additional manual edits before final submission._

- **AI Tools Used:** Google Antigravity.
- **AI-Assisted Parts:** Project scaffolding, synthetic dataset generator (`src/generate_dataset.py`), preprocessing and Logistic Regression pipeline (`src/preprocessing.py`, `src/train_model.py`, `src/predict.py`), Streamlit UI (`app.py`, `.streamlit/config.toml`), automated Pytest suites (`tests/`), technical audit fixes, and documentation (`README.md`, `docs/`, `SUBMISSION_CHECKLIST.md`).
- **Automated Verification Performed:** Executed `pip check`, dataset generation (`python -m src.generate_dataset`), model training and metric recalculation (`python -m src.train_model`), full Pytest unit and `AppTest` UI suites (`pytest -v`), and live Streamlit HTTP health verification.
- **Manual Review / Changes (by submitter):** _[Submitter: review all source files, test the interactive UI and CSV download in your desktop browser, record your demo video, and document any manual changes made here.]_
