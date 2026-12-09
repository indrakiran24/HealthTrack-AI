# HealthTrack AI — Technical Explanation

This guide explains the machine learning concepts and implementation details behind **HealthTrack AI** in clear, beginner-friendly terms for technical evaluations.

## 1. Why Logistic Regression Was Selected

- **Well-suited for multi-class tabular classification:** With multi-hot binary symptom features (0/1), Logistic Regression learns a clear linear weight for how strongly each symptom increases or decreases the log-odds of each health condition.
- **Interpretable & explainable:** Unlike black-box models, every feature weight can be inspected and explained during a technical review.
- **Normalized multi-class score outputs:** Logistic Regression natively supports `predict_proba()` via the softmax function across multiple classes, yielding smooth model confidence scores that sum to 1.0 (note: these outputs are not probability-calibrated on clinical data).
- **Fast and lightweight:** Trains in milliseconds on hundreds of synthetic rows, keeps the saved `.joblib` artifact small, and avoids unnecessary deep learning complexity.

## 2. How Multi-Hot Encoding Works

Machine learning models require numerical arrays rather than raw text strings. Suppose our vocabulary has 26 routine symptoms in alphabetical order.

- Each case is represented as a binary vector of length 26.
- A value of `1` means the symptom is present; `0` means it is absent.
- Unlike one-hot encoding (which sets only **one** position to `1`), **multi-hot encoding** allows **multiple** positions to be `1` simultaneously—matching the reality that users experience several symptoms at once.
- Implemented using Scikit-learn's `MultiLabelBinarizer` inside [`src/preprocessing.py`](../src/preprocessing.py).

## 3. What Features and Labels Mean

- **Features (`X`):** The multi-hot encoded binary matrix where each column corresponds to a specific symptom (e.g., `fever`, `cough`, `headache`) and each row represents one synthetic patient case.
- **Labels (`y`):** The target condition category for each case (e.g., `Common Cold`, `Influenza (Flu)`, `Migraine`, `Sinusitis`, etc. — 8 distinct conditions total).

## 4. How the Model Is Trained

1. **Dataset loading:** `load_dataset()` reads [`data/symptoms_dataset.csv`](../data/symptoms_dataset.csv) and parses symptom strings into lists.
2. **Train/test split before encoding:** `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` splits the data into 80% training and 20% testing **before** fitting `MultiLabelBinarizer`. This prevents data leakage.
3. **Fit encoder on training data only:** `fit_symptom_encoder(X_train_raw)` learns the symptom vocabulary from the training split and transforms `X_train` and `X_test`.
4. **Model fitting:** `LogisticRegression(max_iter=1000, random_state=42)` learns class weights from `(X_train, y_train)`.
5. **Evaluation:** Predictions on the held-out `X_test` are scored with Accuracy, weighted/macro Precision, Recall, F1-score, and a Confusion Matrix.
6. **Persistence:** Both the trained `LogisticRegression` model and the fitted `MultiLabelBinarizer` are saved together in `models/symptom_model.joblib` using `joblib.dump()`.

## 5. What `predict_proba()` Does

When a user clicks **Predict**:
- `model.predict(X)` would return only a single top class label.
- `model.predict_proba(X)` returns an array of scores—one per condition class—computed by applying the softmax transformation to the linear decision scores. All class scores in a row sum to `1.0` (`100%`).

## 6. How the Top Three Predictions Are Selected

In [`src/predict.py`](../src/predict.py):
1. Pair each condition name in `model.classes_` with its corresponding probability score from `predict_proba(features)[0]`.
2. Sort the `(condition, score)` pairs in descending order by score.
3. Slice the first `3` entries (`[:3]`), convert each score to a percentage (`round(score * 100, 1)`), and return them ranked `#1`, `#2`, and `#3`.

## 7. What the Confidence Scores Mean

The displayed percentages (e.g., `78.4%`) indicate **how closely the user's selected symptom combination matches each condition's learned pattern inside our synthetic training dataset**, relative to the other 7 conditions in the model.

They are **model-generated estimates**, NOT real-world clinical probabilities of having a disease.

## 8. Why the Model Is Not Medically Validated

- The dataset in `data/symptoms_dataset.csv` is **100% synthetic**, generated from simplified symptom probability profiles rather than real patient Electronic Health Records (EHRs) or clinical trials.
- The model does not account for symptom severity, duration, age, medical history, vitals, lab tests, or rare/serious diseases.
- Therefore, HealthTrack AI is strictly an **educational ML demonstration** and cannot diagnose, treat, or rule out any medical condition.
