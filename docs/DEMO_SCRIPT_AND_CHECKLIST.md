# HealthTrack AI — Demo Video & Code Walkthrough Scripts

> **Assessment Recording Limits:** Maximum **10 minutes** total duration, maximum **250 MB** file size, **screen share + webcam ON**.  
> **Target Pacing:** ~6.5 to 8 minutes total (Part A: ~3.5 min live app demo; Part B: ~3.5 min code & test walkthrough), leaving a comfortable buffer under 10 minutes.

---

## Pre-Recording Checklist

- [ ] Webcam is ON, centered, well-lit, and microphone audio is clear (record a 5-second test clip first).
- [ ] Close unrelated browser tabs and desktop notifications.
- [ ] Open VS Code / editor in `Health Tracker Ai` with clean font size (14–16pt).
- [ ] Terminal is ready in the project root with `.venv` activated: `.\.venv\Scripts\Activate.ps1`.
- [ ] Verify model artifact exists (`models/symptom_model.joblib`) and tests pass (`pytest`).
- [ ] Configure screen recorder (e.g., OBS Studio / Loom / Zoom) to 1080p or 720p @ 30fps (720p–1080p MP4 at moderate bitrate stays well under 250 MB for 8 minutes).
- [ ] Verify final recorded `.mp4` duration is `<= 10:00` and file size is `<= 250 MB` before submitting.

---

## Part A: Narrated Live Application Demo Script (~3.5 minutes)

### 1. Introduction & App Launch (0:00 – 0:45)
- **Action:** Show terminal in project root. Run `streamlit run app.py`. Wait for browser tab to open at `http://localhost:8501`.
- **Narration:**  
  *"Hi, I'm [Your Name], and this is HealthTrack AI, a machine learning-based symptom checker built in Python and Streamlit as an educational project. Notice right at the top we display a clear educational disclaimer: this is not a medical diagnosis, uses a synthetic dataset, and never collects personal information."*

### 2. Empty-Input Validation (0:45 – 1:15)
- **Action:** Without selecting any symptoms, click **Predict**. Point out the exact warning message: `Please enter at least one symptom`.
- **Narration:**  
  *"First, let's test input validation. If I click Predict with no symptoms selected, the app blocks empty submissions before they ever reach the ML model and displays the exact required message: 'Please enter at least one symptom'."*

### 3. Valid Symptom Selection & Top-3 Prediction Results (1:15 – 2:15)
- **Action:** Open the multiselect dropdown and pick **Fever**, **Chills**, **Body / Muscle Aches**, **Fatigue / Tiredness**, and **Cough**. Click **Predict**. Scroll slightly to show the 3 ranked cards and progress bars, plus the explanation note.
- **Narration:**  
  *"Now let's select five symptoms: fever, chills, body aches, fatigue, and cough, and click Predict. The app loads the pre-trained Logistic Regression model via Joblib—without retraining—encodes these symptoms into a multi-hot vector, calls `predict_proba()`, and returns the top three conditions ranked from highest to lowest score with visual progress bars. As noted below the results, these scores are model-generated estimates from synthetic data, not medically validated probabilities."*

### 4. Save / Download Results as CSV (2:15 – 2:45)
- **Action:** Click **Download Results as CSV**. Open the downloaded `healthtrack_ai_results.csv` briefly (or preview in VS Code / Excel / terminal) to show timestamp, selected symptoms, predicted conditions, and confidence scores.
- **Narration:**  
  *"Users can save their results locally with one click using Download Results as CSV. No account or personal data is required. Looking at the CSV, it records the timestamp, selected symptoms, ranked condition names, and confidence scores."*

### 5. Clear Selection & Emergency Red-Flag Warning (2:45 – 3:30)
- **Action:** Click **Clear Symptoms**. Then select **Chest Pain (Emergency Red Flag)** and **Cough**, and click **Predict**. Show the red urgent-care warning banner and confirm no routine ML predictions are shown. Click **Model Evaluation & Synthetic Dataset Details** expander briefly to show metrics and confusion matrix.
- **Narration:**  
  *"Clicking Clear Symptoms resets the form cleanly. Next, let's demonstrate safety handling: if a user selects an emergency red-flag symptom such as Chest Pain, HealthTrack AI intercepts it immediately, displays an urgent-care warning to seek immediate medical attention, and suppresses routine model predictions so the app is never misused as a substitute for emergency care."*

---

## Part B: Code, Dataset, Model & Testing Walkthrough Script (~3.5 minutes)

### 6. Project Structure & Synthetic Dataset (3:30 – 4:30)
- **Action:** Switch to VS Code file explorer. Expand `data/`, `models/`, `src/`, `tests/`. Open `data/symptoms_dataset.csv` (first ~15 lines) and briefly show `src/generate_dataset.py`.
- **Narration:**  
  *"Here is our modular project structure: `data/` holds `symptoms_dataset.csv`, `models/` holds the saved `symptom_model.joblib` and `model_metrics.json`, `src/` separates data generation, preprocessing, training, and prediction, and `tests/` holds our Pytest suite. In `symptoms_dataset.csv`, each row maps a semicolon-separated combination of symptoms to one of eight synthetic health conditions across 960 balanced cases."*

### 7. Preprocessing & Model Training (4:30 – 5:30)
- **Action:** Open `src/preprocessing.py` and `src/train_model.py`. Highlight `train_test_split`, `MultiLabelBinarizer` fitted only on `X_train_raw`, `LogisticRegression`, and `joblib.dump`.
- **Narration:**  
  *"In `train_model.py`, we split the dataset 80/20 with stratification and `random_state=42` before fitting `MultiLabelBinarizer` on the training split only, preventing data leakage. Each symptom combination becomes a binary multi-hot vector. We then train a multi-class Logistic Regression model, evaluate accuracy, precision, recall, F1-score, and the confusion matrix on the test set, and save both the model and encoder with Joblib."*

### 8. Prediction Logic & Safety Guards (5:30 – 6:15)
- **Action:** Open `src/predict.py`. Point to empty-input check, `detect_emergency_symptoms`, `model.predict_proba(features)`, sorting descending `[:top_k]`, and the `try/except` fallback returning `Unable to predict conditions at this time`.
- **Narration:**  
  *"In `predict.py`, `predict_conditions()` enforces validation first, checks for emergency red-flag symptoms second, and only then transforms known symptoms and calls `model.predict_proba()` to sort and return the top three conditions. If the model fails to load, throws an exception, or receives only unsupported symptoms, it safely returns 'Unable to predict conditions at this time'."*

### 9. Automated Tests Execution & Wrap-Up (6:15 – 7:15)
- **Action:** Open terminal in VS Code and run `pytest -v`. Wait for all tests to show `PASSED`.
- **Narration:**  
  *"Finally, let's run our automated test suite with `pytest -v`. Every test passes—covering dataset loading, multi-hot preprocessing, model training and Joblib reload, top-3 ordered confidence scores, empty-input and prediction-failure exact messages, emergency symptom blocking, and CSV export. Thank you for watching!"*
