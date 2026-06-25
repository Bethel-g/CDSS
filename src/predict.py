import pandas as pd
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train_model import ALL_SYMPTOMS, LAB_TESTS, RISK_DESCRIPTIONS, compute_risk_from_vitals

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def predict_symptom(models, patient_data):
    info = models.get("models_info", {})

    symptom_data = {sym: patient_data.get(sym, 0) for sym in ALL_SYMPTOMS}
    df = pd.DataFrame([symptom_data])
    X = df[ALL_SYMPTOMS].values

    disease_classes = info.get("disease_classes", [])
    results = {}

    if "rf_disease_model" in models:
        rf = models["rf_disease_model"]
        pred = rf.predict(X)[0]
        if hasattr(rf, "predict_proba"):
            probs = rf.predict_proba(X)
            prob_array = probs[0] if isinstance(probs, list) else probs
            confidence = float(np.max(prob_array[0])) * 100 if len(prob_array.shape) > 1 else float(prob_array[pred]) * 100
        else:
            confidence = 100.0
        disease = disease_classes[pred] if pred < len(disease_classes) else "Unknown"
        results["disease"] = disease
        results["disease_confidence"] = round(confidence, 1)
    else:
        results["disease"] = "Unknown"
        results["disease_confidence"] = 0.0

    results["lab_tests"] = LAB_TESTS.get(results["disease"].strip(), ["General Health Panel"])

    age = patient_data.get("age", 35)
    systolic_bp = patient_data.get("systolic_bp", 120)
    diastolic_bp = patient_data.get("diastolic_bp", 80)
    bmi = patient_data.get("bmi", 24)
    blood_sugar = patient_data.get("blood_sugar", 95)
    hemoglobin = patient_data.get("hemoglobin", 14)

    risk = compute_risk_from_vitals(age, systolic_bp, diastolic_bp, bmi,
                                     blood_sugar, hemoglobin, results["disease"])
    results["risk_level"] = risk
    results["risk_confidence"] = {"Low": 85, "Medium": 80, "High": 90}.get(risk, 80)
    results["risk_description"] = RISK_DESCRIPTIONS.get(risk, "")

    if "disease_model" in models:
        dt_pred = models["disease_model"].predict(X)[0]
        results["dt_disease"] = disease_classes[dt_pred] if dt_pred < len(disease_classes) else "Unknown"

    if "logistic_model" in models and "scaler" in models:
        X_scaled = models["scaler"].transform(X)
        lr_pred = models["logistic_model"].predict(X_scaled)[0]
        results["lr_disease"] = disease_classes[lr_pred] if lr_pred < len(disease_classes) else "Unknown"
        lr_probs = models["logistic_model"].predict_proba(X_scaled)
        results["lr_confidence"] = round(float(np.max(lr_probs[0])) * 100, 1)

    if "knn_model" in models and "scaler" in models:
        X_scaled = models["scaler"].transform(X)
        knn_pred = models["knn_model"].predict(X_scaled)[0]
        results["knn_disease"] = disease_classes[knn_pred] if knn_pred < len(disease_classes) else "Unknown"

    if "multioutput_model" in models:
        multi_pred = models["multioutput_model"].predict(X)[0]
        results["multi_disease"] = disease_classes[multi_pred[0]] if multi_pred[0] < len(disease_classes) else "Unknown"

    return results


def predict_nubira(models, patient_data):
    info = models.get("nubira_info", {})
    vital_features = info.get("vital_features", [])
    diagnosis_classes = info.get("diagnosis_classes", [])

    vital_data = {}
    for col in vital_features:
        val = patient_data.get(col, patient_data.get({
            "age": "age", "temperature": "temperature", "pulse": "pulse",
            "bmi": "bmi", "oxygen_saturation": "oxygen_saturation",
            "blood_pressure_systolic": "blood_pressure_systolic",
            "blood_pressure_diastolic": "blood_pressure_diastolic",
        }.get(col, col), 0))
        vital_data[col] = val

    X_vitals = pd.DataFrame([vital_data])[vital_features].values

    complaint = patient_data.get("chief_complaint", "")
    if not complaint:
        complaint = ""

    if "nubira_vectorizer" in models:
        X_text = models["nubira_vectorizer"].transform([complaint])
    else:
        from scipy.sparse import csr_matrix
        X_text = csr_matrix((1, 200))

    from scipy.sparse import hstack
    X = hstack([X_vitals, X_text])

    if "nubira_scaler" in models:
        X_scaled = models["nubira_scaler"].transform(X)

    results = {}
    if "nubira_rf" in models:
        rf = models["nubira_rf"]
        pred = rf.predict(X_scaled)[0]
        probs = rf.predict_proba(X_scaled)
        confidence = float(np.max(probs[0])) * 100
        diagnosis = diagnosis_classes[pred] if pred < len(diagnosis_classes) else "Unknown"
        results["disease"] = diagnosis
        results["disease_confidence"] = round(confidence, 1)
    else:
        results["disease"] = "Unknown"
        results["disease_confidence"] = 0.0

    age = patient_data.get("age", 35)
    systolic_bp = patient_data.get("blood_pressure_systolic", 120)
    diastolic_bp = patient_data.get("blood_pressure_diastolic", 80)
    bmi = patient_data.get("bmi", 24)

    risk = compute_risk_from_vitals(age, systolic_bp, diastolic_bp, bmi, 95, 14, results["disease"])
    results["risk_level"] = risk
    results["risk_description"] = RISK_DESCRIPTIONS.get(risk, "")

    results["lab_tests"] = ["Based on Nubira clinical assessment"]
    results["nubira_complaint"] = complaint

    return results


def get_lab_recommendations(disease):
    return LAB_TESTS.get(disease, ["General Health Panel"])


def predict_batch_symptom(models, df):
    results = []
    for _, row in df.iterrows():
        patient_data = row.to_dict()
        result = predict_symptom(models, patient_data)
        results.append(result)
    return results


def predict_batch_nubira(models, df):
    results = []
    for _, row in df.iterrows():
        patient_data = row.to_dict()
        result = predict_nubira(models, patient_data)
        results.append(result)
    return results
