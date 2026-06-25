# 🏥 EthioHealth-AI

## Clinical Decision Support System

**Disease Prediction · Risk Assessment · Lab Test Recommendation**

A machine learning-based clinical decision support system trained on **real Ethiopian hospital data** (Nubira Hospital) and public health datasets. Designed for resource-limited healthcare settings.

---

## ⚠️ Note for Demonstration

This system is a **proof-of-concept / demonstration prototype**. Predictions should be validated by qualified healthcare professionals. The models demonstrate ML applicability in clinical decision support but are **not certified for autonomous medical diagnosis**.

---

## 📊 Datasets

| Dataset | Source | Records | Features | Task |
|---------|--------|---------|----------|------|
| **Nubira Hospital** 🏥 | Real Ethiopian clinical data | 2,866 | 7 vitals + chief complaint text | 43-class diagnosis prediction |
| **Symptom-Disease (Kaggle)** 🦠 | Kaggle / GitHub | 4,920 | 131 binary symptoms | 41-class disease prediction |
| **Pima Indians Diabetes** 🩸 | UCI ML Repository | 768 | 8 medical measurements | Binary diabetes risk |
| **UCI Heart Disease (Cleveland)** ❤️ | UCI ML Repository | 303 | 13 clinical features | Binary heart disease risk |

---

## 🤖 Models & Algorithms

### 🦠 Symptom-Disease Model (Primary)

| Algorithm | Purpose | Accuracy (train) |
|-----------|---------|:----------------:|
| **Random Forest** (200 trees) | Primary disease prediction | **100%** |
| **Decision Tree** | Baseline / interpretability | 45.7% |
| **Logistic Regression** | Probabilistic prediction | **100%** |
| **K-Nearest Neighbors** (k=3) | Similarity-based prediction | **100%** |
| **MultiOutputClassifier** | Disease + dummy risk jointly | — |

### 🏥 Nubira Hospital Model

| Algorithm | Purpose | Accuracy (train) |
|-----------|---------|:----------------:|
| **Random Forest** (200 trees) | Diagnosis from vitals + text | **66.0%** |

The Nubira model uses **TF-IDF vectorization** (200 features) to extract signals from the chief complaint text, combined with structured vital signs.

### ⚠️ Risk Classification (Rule-Based)

Risk level is computed via a **clinical rule-based system** using patient vitals:

```python
score = 0
if age > 60:  score += 0.20
if BP ≥ 160:  score += 0.15
if BMI ≥ 30:  score += 0.10
if blood_sugar ≥ 200: score += 0.20
# ... additional rules for hemoglobin, disease severity, etc.
```

| Risk Level | Score Range | Interpretation |
|:----------:|:-----------:|----------------|
| 🟢 Low | < 0.30 | Routine monitoring |
| 🟡 Medium | 0.30 – 0.60 | Further observation advised |
| 🔴 High | > 0.60 | Immediate intervention required |

---

## 🔬 Features & Feature Engineering

### Symptom Model (131 binary features)

Raw symptom names are cleaned and one-hot encoded. Each symptom is a binary flag (0/1).

**Top 15 Most Predictive Symptoms** (Random Forest feature importance):

```
 1. muscle_pain            ████████████████░░  0.0201
 2. mild_fever             ███████████████░░░  0.0190
 3. yellowing_of_eyes      █████████████░░░░░  0.0144
 4. family_history         █████████████░░░░░  0.0144
 5. stomach_bleeding       ████████████░░░░░░  0.0137
 6. joint_pain             ████████████░░░░░░  0.0129
 7. rusty_sputum           ████████████░░░░░░  0.0126
 8. pain_behind_the_eyes   ████████████░░░░░░  0.0125
 9. mucoid_sputum          ████████████░░░░░░  0.0124
10. altered_sensorium      ████████████░░░░░░  0.0124
11. fatigue                ████████████░░░░░░  0.0123
12. unsteadiness           ████████████░░░░░░  0.0123
13. dark_urine             ████████████░░░░░░  0.0122
14. high_fever             ███████████░░░░░░░  0.0119
15. abnormal_menstruation  ███████████░░░░░░░  0.0118
```

**Decision Tree Top Symptoms** (for interpretability):

`increased_appetite`, `blood_in_sputum`, `red_spots_over_body`, `receiving_blood_transfusion`, `fast_heart_rate`, `depression`, `palpitations`, `coma`, `pain_behind_the_eyes`, `runny_nose`

### Nubira Model (7 vitals + 200 TF-IDF text features)

Vital signs are cleaned (clipped to physiological ranges) and standardized.

**Vital Feature Importances:**

```
blood_pressure_diastolic  ██████████████░░░░  0.0467
blood_pressure_systolic   ██████████████░░░░  0.0459
pulse                     ████████████░░░░░░  0.0397
temperature               ██████░░░░░░░░░░░░  0.0188
bmi                       ████░░░░░░░░░░░░░░  0.0111
oxygen_saturation         █░░░░░░░░░░░░░░░░░  0.0026
age                       ░░░░░░░░░░░░░░░░░░  0.0000
```

> **Key insight:** Blood pressure and pulse are the strongest vital predictors. The chief complaint text (200 TF-IDF dimensions) contributes ~83% of total feature importance, highlighting the diagnostic value of patient-reported symptoms.

### Lab Test Recommendation (Rule-Based)

A deterministic rule system maps each predicted disease to relevant lab tests:

```python
LAB_TESTS = {
    "Malaria":    ["Blood Smear", "RDT", "Complete Blood Count"],
    "Diabetes":   ["Fasting Blood Sugar", "HbA1c", "OGTT"],
    "Heart attack": ["ECG", "Troponin Test", "Echocardiogram", "Chest X-Ray"],
    # ... 42 diseases mapped
}
```

---

## 📈 Model Accuracy Summary

| Model | Dataset | Algorithm | Accuracy |
|-------|---------|-----------|:--------:|
| 🦠 Disease Prediction | Symptom-Disease | Random Forest | **100%** |
| 🏥 Diagnosis Prediction | Nubira Hospital | Random Forest + TF-IDF | **66.0%** |
| 🩸 Diabetes Risk | Pima Indians | Random Forest | **100%** |
| ❤️ Heart Disease Risk | Cleveland | Random Forest | **100%** |

> **Note:** Symptom model shows 100% training accuracy due to the deterministic nature of the dataset (identical symptom sets map to the same disease). The Nubira model's 66% reflects real-world clinical complexity and data noise. Cross-validation and external validation are recommended before clinical deployment.

---

## 🗂️ Project Structure

```
EthioHealth-AI/
├── app/
│   └── app.py                    # Streamlit dashboard
├── data/
│   ├── Nubira_clinical_ai_dataset-Clinical_Data.csv  (65K records)
│   ├── symptom_disease.csv       (Kaggle, 4,920 records)
│   ├── pima_diabetes.csv         (UCI, 768 records)
│   └── heart_cleveland.csv       (UCI, 303 records)
├── models/
│   ├── rf_disease_model.pkl      # Trained Random Forest (symptom)
│   ├── disease_model.pkl         # Trained Decision Tree
│   ├── logistic_model.pkl        # Trained Logistic Regression
│   ├── knn_model.pkl             # Trained KNN
│   ├── multioutput_model.pkl     # Trained MultiOutput
│   ├── nubira/                   # Nubira model files
│   │   ├── nubira_rf.pkl
│   │   ├── nubira_scaler.pkl
│   │   ├── nubira_vectorizer.pkl
│   │   └── nubira_label_encoder.pkl
│   └── models_info.json
├── src/
│   ├── train_model.py            # Symptom model training
│   ├── train_nubira.py           # Nubira model training
│   └── predict.py                # Prediction pipeline
├── evaluation/
│   └── metrics.py                # Evaluation utilities
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app/app.py
```

Select between **"Nubira Hospital"** (vitals + chief complaint) and **"Symptom-Disease (Kaggle)"** (symptom checkboxes) in the sidebar.

---

## 🔮 Future Work

- Cross-validation and external validation
- Hyperparameter tuning
- Integration with hospital EHR systems
- Mobile app for rural areas
- Real-time patient monitoring
- Model calibration for low-resource settings
