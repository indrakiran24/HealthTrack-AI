# HealthTrack AI — Machine Learning Symptom Checker

> **Educational disclaimer:** This application is for educational purposes only and is not a medical diagnosis. The dataset is synthetically generated and has not been clinically validated. Always seek professional medical advice for health concerns.

## 1. Project Overview

**HealthTrack AI** is a Python machine-learning web application built with Scikit-learn and Streamlit. Users select symptoms, which are converted into a numerical multi-hot vector and passed to a pre-trained multi-class Logistic Regression model. The application displays the three highest-ranked potential condition suggestions with model scores.

The application also includes input validation, emergency red-flag handling, prediction error handling, and CSV export functionality. It does not collect personally identifiable information (PII).

## 2. Problem Statement

This project demonstrates how a machine-learning workflow can be integrated into a user-facing application. It covers dataset preparation, feature preprocessing, model training and evaluation, model persistence, inference through a web interface, and automated testing.

Because this is a health-related demonstration, the application includes explicit safety boundaries. It must not be treated as a clinical diagnostic tool.

## 3. Project Objectives

- Generate a reproducible synthetic symptom-condition dataset covering eight condition labels.
- Split the data before fitting the symptom encoder to reduce train/test leakage.
- Train and evaluate a multi-class Logistic Regression model using multi-hot symptom features.
- Save the trained model and encoder with Joblib so the application can load them without retraining on each interaction.
- Build a Streamlit interface with symptom validation, red-flag handling, ranked predictions, and CSV export.
- Test core model logic, failure cases, safety handling, and Streamlit UI workflows with Pytest.

## 4. Features

- **Multi-symptom selection:** Searchable symptom multiselect and a Clear Symptoms control.
- **Empty-input validation:** Displays `Please enter at least one symptom` when the user submits without selecting a symptom.
- **Model inference:** Loads the saved model artifact and ranks condition labels using `predict_proba()`.
- **Top-three results:** Displays up to three ranked suggestions with score visualizations.
- **Emergency red-flag handling:** Detects configured red-flag symptoms and displays an urgent-care warning instead of routine model predictions.
- **Prediction failure handling:** Displays `Unable to predict conditions at this time` when prediction cannot be completed.
- **CSV export:** Provides a download containing selected symptoms, prediction results, scores, timestamp, and educational notice.
- **Model evaluation panel:** Displays stored evaluation metrics and the confusion matrix.

## 5. Technology Stack

- **Python 3.10+** — application and ML pipeline
- **Streamlit** — web interface
- **Pandas and NumPy** — dataset handling and numerical operations
- **Scikit-learn** — `MultiLabelBinarizer`, `train_test_split`, `LogisticRegression`, and evaluation metrics
- **Joblib** — model artifact persistence
- **Pytest** — unit and Streamlit UI integration tests

## 6. Project Structure

```text
Health Tracker Ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── symptoms_dataset.csv
├── models/
│   ├── symptom_model.joblib
│   └── model_metrics.json
├── docs/
│   └── TECHNICAL_EXPLANATION.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── generate_dataset.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
└── tests/
    ├── __init__.py
    ├── test_app_logic.py
    └── test_ui_app.py
```

The `src/` directory separates configuration, dataset generation, preprocessing, model training, and prediction logic. The `tests/` directory contains logic and Streamlit UI tests. The `docs/` directory contains the technical explanation.

## 7. Dataset

- **File:** `data/symptoms_dataset.csv`
- **Size:** 960 synthetic records, with 120 records per condition label.
- **Features:** Combinations of 26 routine symptoms, stored as semicolon-separated values.
- **Labels:** Common Cold, Influenza (Flu), Seasonal Allergies, Acute Gastroenteritis, Migraine, Tension Headache, Acute Bronchitis, and Sinusitis.
- **Generation:** `src/generate_dataset.py` creates symptom combinations using condition-specific probabilistic profiles, baseline noise of `0.03`, and a fixed random seed of `42`.
- **Observed dataset structure:** The dataset contains 762 unique `(symptom_set, condition)` combinations. Some symptom sets occur more than once.
- **Limitation:** These are generated examples, not real patient records or clinically sourced observations.

Regenerate the dataset with:

```bash
python -m src.generate_dataset
```

## 8. Machine-Learning Approach

The application uses **multi-class Logistic Regression** from `sklearn.linear_model`.

Each symptom is represented as a feature. The classifier learns weights associated with the symptom features for each condition label. At inference time, `predict_proba()` returns a score for each class, and the application sorts those scores to display the highest-ranked suggestions.

Logistic Regression was selected because it is a relatively simple, efficient baseline for multi-class classification with tabular binary features. It is also easier to inspect and explain than a more complex model.

The displayed scores are model outputs, not medically meaningful probabilities. They have not been clinically calibrated.

## 9. Preprocessing

Preprocessing is implemented in `src/preprocessing.py`.

1. Symptom strings are parsed, trimmed, normalized, and deduplicated.
2. `MultiLabelBinarizer` converts each symptom list into a fixed-length binary feature vector.
3. The dataset is split into training and test sets before the encoder is fitted.
4. The encoder is fitted on training symptoms and then applied to test data and user inputs.
5. Unsupported symptom values are handled without allowing the application to crash.

For example, `["fever", "cough"]` becomes a vector with `1` for the corresponding symptom columns and `0` for the other known symptom columns.

## 10. Model Training and Evaluation

Training is implemented in `src/train_model.py`.

1. Load the synthetic dataset, generating it if it is missing.
2. Split the data into 80% training data (768 rows) and 20% test data (192 rows), using stratification and `random_state=42`.
3. Fit the symptom encoder on the training split.
4. Train `LogisticRegression(max_iter=1000, random_state=42)`.
5. Evaluate the model on the held-out test split.
6. Save the model, encoder, class labels, known symptoms, random seed, and metrics to `models/symptom_model.joblib`; save the metrics separately to `models/model_metrics.json`.

### Reported synthetic test-split metrics

- **Accuracy:** 95.31%
- **Weighted precision:** 95.65%
- **Weighted recall:** 95.31%
- **Weighted F1-score:** 95.19%
- **Accuracy on strictly unseen symptom combinations:** 93.85%

The test split contains exact symptom-set overlap between some training and test records (approximately 32.3% of test rows). The reported results describe performance on this generated dataset and split only. They must not be interpreted as real-world or clinical diagnostic accuracy.

Retrain the model with:

```bash
python -m src.train_model
```

## 11. Prediction Workflow

Prediction logic is implemented in `src/predict.py`.

1. **Validate input:** If no symptoms are selected, return `Please enter at least one symptom`.
2. **Check red flags:** Check for configured emergency symptoms. If one is present, show the urgent-care warning and do not show routine model predictions.
3. **Encode input:** Convert supported symptoms into the same multi-hot feature format used during training.
4. **Generate scores:** Call `model.predict_proba()` on the encoded input.
5. **Rank results:** Pair the class labels with their scores, sort in descending order, and return up to three suggestions.
6. **Handle failures:** If the model is unavailable or inference fails, return `Unable to predict conditions at this time`.

## 12. Installation

Run these commands from the project root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, allow it for this terminal session only:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

pip install -r requirements.txt
```

For macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 13. Run the Application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, typically `http://localhost:8501`.

## 14. Run Automated Tests

```bash
pytest -v
```

The submission checklist records the test run and the specific areas covered. Re-run the tests after making code changes.

## 15. Example Input and Output

**Example input:** Fever, Chills, Body / Muscle Aches, Fatigue / Tiredness, Cough.

**Illustrative model output from the recorded run:**

1. Influenza (Flu) — 95.22%
2. Acute Bronchitis — 4.11%
3. Acute Gastroenteritis — 0.24%

These values are example outputs from the synthetic model, not medical probabilities. Actual results depend on the selected symptoms and the saved model artifact.

**Other expected behaviours:**

- Empty symptom submission: `Please enter at least one symptom`
- Unavailable model or failed prediction: `Unable to predict conditions at this time`
- Configured emergency symptom: urgent-care warning; routine predictions are suppressed.
- CSV export: downloads the displayed result data.

## 16. Limitations and Safety

- **Educational use only:** This application does not provide a medical diagnosis.
- **Synthetic dataset:** The generated records do not represent real patients and do not capture medical history, age, vital signs, laboratory results, symptom severity, or duration.
- **Uncalibrated scores:** `predict_proba()` outputs are model scores derived from the synthetic training data; they are not calibrated clinical probabilities.
- **No treatment advice:** Do not use the application to diagnose, treat, or rule out a condition. Consult a qualified healthcare professional. Seek emergency care for serious symptoms.
- **Privacy:** The application does not require user accounts or intentionally collect PII. The CSV download is generated from selected symptoms and prediction output.

## 17. Possible Future Improvements

- Add symptom severity and duration as carefully designed features.
- Evaluate probability calibration and cross-validation.
- Improve accessibility and add additional language support.
- Explore appropriately licensed, clinician-curated datasets for research, with suitable validation and governance.

## 18. AI Tools Usage

AI tools were used as development assistants during this project. This disclosure identifies the tools and areas in which assistance was used; it does not imply that the tools independently validated the application.

- **Tools used:** ChatGPT and Google Antigravity.
- **Areas where assistance was used:** Project planning and scaffolding; assistance with Python implementation across dataset generation, preprocessing, model training and prediction; Streamlit UI development; test-case development and debugging; and review/editing of technical documentation.
- **Verification recorded for this project:** The project checklist records a 20-test Pytest run, dataset and model checks, metric recalculation, dependency checking, and a local Streamlit health endpoint check. These checks verify the recorded software behaviours; they do not establish clinical validity.
- **Developer responsibility:** The project owner is responsible for reviewing the submitted implementation, understanding the design decisions, checking the running application, and accurately describing any changes personally made. Do not claim manual verification of browser behaviour or code that has not actually been reviewed.
- **Limitations:** The dataset is synthetic and the application is an educational prototype, not a clinically validated diagnostic system.

AI assistance is disclosed here in accordance with the assessment instructions. The implementation and its limitations should be explained accurately during the code walkthrough.
