import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)

ALL_SYMPTOMS = sorted([
    "abdominal_pain", "abnormal_menstruation", "acidity", "acute_liver_failure",
    "altered_sensorium", "anxiety", "back_pain", "belly_pain", "blackheads",
    "bladder_discomfort", "blister", "blood_in_sputum", "bloody_stool",
    "blurred_and_distorted_vision", "breathlessness", "brittle_nails", "bruising",
    "burning_micturition", "chest_pain", "chills", "cold_hands_and_feets", "coma",
    "congestion", "constipation", "continuous_feel_of_urine", "continuous_sneezing",
    "cough", "cramps", "dark_urine", "dehydration", "depression", "diarrhoea",
    "dischromic_patches", "distention_of_abdomen", "dizziness", "drying_and_tingling_lips",
    "enlarged_thyroid", "excessive_hunger", "extra_marital_contacts", "family_history",
    "fast_heart_rate", "fatigue", "fluid_overload", "foul_smell_of_urine", "headache",
    "high_fever", "hip_joint_pain", "history_of_alcohol_consumption", "increased_appetite",
    "indigestion", "inflammatory_nails", "internal_itching", "irregular_sugar_level",
    "irritability", "irritation_in_anus", "itching", "joint_pain", "knee_pain",
    "lack_of_concentration", "lethargy", "loss_of_appetite", "loss_of_balance",
    "loss_of_smell", "malaise", "mild_fever", "mood_swings", "movement_stiffness",
    "mucoid_sputum", "muscle_pain", "muscle_wasting", "muscle_weakness", "nausea",
    "neck_pain", "nodal_skin_eruptions", "obesity", "pain_behind_the_eyes",
    "pain_during_bowel_movements", "pain_in_anal_region", "painful_walking",
    "palpitations", "passage_of_gases", "patches_in_throat", "phlegm", "polyuria",
    "prominent_veins_on_calf", "puffy_face_and_eyes", "pus_filled_pimples",
    "receiving_blood_transfusion", "receiving_unsterile_injections", "red_sore_around_nose",
    "red_spots_over_body", "redness_of_eyes", "restlessness", "runny_nose",
    "rusty_sputum", "scurring", "shivering", "silver_like_dusting", "sinus_pressure",
    "skin_peeling", "skin_rash", "slurred_speech", "small_dents_in_nails",
    "spinning_movements", "spotting_urination", "stiff_neck", "stomach_bleeding",
    "stomach_pain", "sunken_eyes", "sweating", "swelled_lymph_nodes", "swelling_joints",
    "swelling_of_stomach", "swollen_blood_vessels", "swollen_extremeties",
    "swollen_legs", "throat_irritation", "toxic_look_typhos", "ulcers_on_tongue",
    "unsteadiness", "visual_disturbances", "vomiting", "watering_from_eyes",
    "weakness_in_limbs", "weakness_of_one_body_side", "weight_gain", "weight_loss",
    "yellow_crust_ooze", "yellow_urine", "yellowing_of_eyes", "yellowish_skin",
])

RISK_VITALS_COLS = ["age", "systolic_bp", "diastolic_bp", "bmi", "blood_sugar", "hemoglobin"]

LAB_TESTS = {
    "Malaria": ["Blood Smear", "Rapid Diagnostic Test (RDT)", "Complete Blood Count"],
    "Typhoid": ["Widal Test", "Blood Culture", "Stool Culture"],
    "Pneumonia": ["Chest X-Ray", "Complete Blood Count", "Sputum Culture"],
    "Tuberculosis": ["Chest X-Ray", "Sputum Smear Microscopy", "GeneXpert", "Mantoux Test"],
    "Diabetes": ["Fasting Blood Sugar", "HbA1c", "Oral Glucose Tolerance Test"],
    "Hypertension": ["Blood Pressure Measurement", "ECG", "Lipid Profile", "Serum Creatinine"],
    "Dengue": ["Complete Blood Count", "NS1 Antigen Test", "IgM/IgG Antibody Test"],
    "Heart attack": ["ECG", "Troponin Test", "Echocardiogram", "Chest X-Ray"],
    "Hepatitis B": ["HBsAg Test", "Liver Function Test", "HBV DNA PCR"],
    "Hepatitis C": ["Anti-HCV Test", "Liver Function Test", "HCV RNA PCR"],
    "Fungal infection": ["Skin Scraping", "Fungal Culture", "KOH Mount"],
    "Common Cold": ["Complete Blood Count", "Viral Antigen Test"],
    "AIDS": ["HIV Rapid Test", "CD4 Count", "Viral Load"],
    "Urinary tract infection": ["Urinalysis", "Urine Culture", "Complete Blood Count"],
    "Gastroenteritis": ["Stool Examination", "Stool Culture", "Complete Blood Count"],
    "Hypoglycemia": ["Fasting Blood Sugar", "Glucose Tolerance Test", "Insulin Level"],
    "Hyperthyroidism": ["TSH", "T3", "T4", "Thyroid Antibodies"],
    "Hypothyroidism": ["TSH", "T3", "T4"],
    "Arthritis": ["Rheumatoid Factor", "Anti-CCP", "X-Ray of Joints", "CRP"],
    "Migraine": ["CT Scan", "MRI Brain", "Neurological Exam"],
    "Cervical spondylosis": ["X-Ray Cervical Spine", "MRI Neck", "NCV Test"],
    "GERD": ["Upper GI Endoscopy", "pH Monitoring", "Barium Swallow"],
    "Drug Reaction": ["Complete Blood Count", "Liver Function Test", "Skin Biopsy"],
    "Acne": ["Skin Examination", "Hormonal Profile"],
    "Psoriasis": ["Skin Biopsy", "Complete Blood Count"],
    "Jaundice": ["Liver Function Test", "Bilirubin Test", "Complete Blood Count"],
    "Chicken pox": ["Complete Blood Count", "VZV Serology"],
    "Alcoholic hepatitis": ["Liver Function Test", "PT/INR", "Abdominal Ultrasound"],
    "Bronchial Asthma": ["Pulmonary Function Test", "Chest X-Ray", "Allergy Test"],
    "Peptic ulcer diseae": ["Upper GI Endoscopy", "H. Pylori Test", "Stool Occult Blood"],
    "Chronic cholestasis": ["Liver Function Test", "Ultrasound Abdomen", "MRCP"],
    "(vertigo) Paroymsal  Positional Vertigo": ["Dix-Hallpike Test", "Audiometry", "MRI Brain"],
    "Osteoarthristis": ["X-Ray of Joints", "MRI", "CRP"],
    "Dimorphic hemmorhoids(piles)": ["Proctoscopy", "Colonoscopy"],
    "Hepatitis E": ["Anti-HEV IgM", "Liver Function Test", "RT-PCR"],
    "Hepatitis D": ["Anti-HDV", "Liver Function Test", "HDV RNA PCR"],
    "Impetigo": ["Skin Swab Culture", "Complete Blood Count"],
    "Hepatitis A": ["Anti-HAV IgM", "Liver Function Test"],
    "Varicose veins": ["Doppler Ultrasound", "Venous Duplex Scan"],
    "Paralysis (brain hemorrhage)": ["CT Head", "MRI Brain", "Angiography"],
    "hepatitis A": ["Anti-HAV IgM", "Liver Function Test"],
    "Allergy": ["Allergy Skin Test", "IgE Level", "Complete Blood Count"],
}

RISK_DESCRIPTIONS = {
    "Low": "Patient is at low risk. Routine monitoring recommended.",
    "Medium": "Patient is at moderate risk. Further observation and follow-up advised.",
    "High": "Patient is at high risk. Immediate medical intervention required.",
}


def clean_symptom_name(name):
    name = str(name).strip().lower()
    name = name.replace(" ", "_").replace("-", "_")
    return name


def preprocess_symptom_disease():
    df = pd.read_csv(os.path.join(DATA_DIR, "symptom_disease.csv"))
    print(f"Loaded symptom-disease dataset: {df.shape}")

    df["Disease"] = df["Disease"].str.strip()

    records = []
    for _, row in df.iterrows():
        disease = row["Disease"].strip()
        symptoms = set()
        for i in range(1, 18):
            col = f"Symptom_{i}"
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                symptoms.add(clean_symptom_name(val))
        record = {"disease": disease}
        for sym in ALL_SYMPTOMS:
            record[sym] = 1 if sym in symptoms else 0
        records.append(record)

    result = pd.DataFrame(records)
    print(f"Preprocessed: {len(result)} rows, {len(ALL_SYMPTOMS)} symptom features")
    return result


def preprocess_pima_diabetes():
    df = pd.read_csv(os.path.join(DATA_DIR, "pima_diabetes.csv"))
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Outcome": "target"})
    df["target"] = df["target"].map({0: "No Diabetes", 1: "Diabetes"})
    print(f"Loaded Pima Diabetes: {df.shape}")
    return df


def preprocess_heart_cleveland():
    df = pd.read_csv(os.path.join(DATA_DIR, "heart_cleveland.csv"))
    df.columns = df.columns.str.strip()
    df["target"] = df["class"].apply(lambda x: "Heart Disease" if x > 0 else "No Heart Disease")
    df = df.drop(columns=["class"])
    print(f"Loaded Heart Cleveland: {df.shape}")
    return df


def compute_risk_from_vitals(age, systolic_bp, diastolic_bp, bmi, blood_sugar, hemoglobin, disease=None):
    risk_score = 0.0

    if age > 60:
        risk_score += 0.20
    elif age > 50:
        risk_score += 0.12
    elif age > 40:
        risk_score += 0.06

    if systolic_bp >= 180:
        risk_score += 0.20
    elif systolic_bp >= 160:
        risk_score += 0.15
    elif systolic_bp >= 140:
        risk_score += 0.10
    elif systolic_bp >= 130:
        risk_score += 0.05

    if diastolic_bp >= 110:
        risk_score += 0.15
    elif diastolic_bp >= 90:
        risk_score += 0.10

    if bmi >= 35:
        risk_score += 0.15
    elif bmi >= 30:
        risk_score += 0.10
    elif bmi >= 25:
        risk_score += 0.05

    if blood_sugar >= 200:
        risk_score += 0.20
    elif blood_sugar >= 140:
        risk_score += 0.12
    elif blood_sugar >= 126:
        risk_score += 0.08

    if hemoglobin < 10:
        risk_score += 0.10
    elif hemoglobin < 12:
        risk_score += 0.05

    severe_diseases = ["Tuberculosis", "AIDS", "Heart attack",
                        "Paralysis (brain hemorrhage)", "Meningitis"]
    if disease and any(sd.lower() in disease.lower() for sd in severe_diseases):
        risk_score += 0.15

    if disease and "Diabetes" in disease:
        risk_score += 0.10

    risk_score = min(1.0, max(0.0, risk_score))

    if risk_score < 0.30:
        return "Low"
    elif risk_score < 0.60:
        return "Medium"
    return "High"


def train_symptom_model():
    print("=" * 60)
    print("Training Symptom-Disease Model (Kaggle Dataset)")
    print("=" * 60)
    df = preprocess_symptom_disease()

    symptom_cols = ALL_SYMPTOMS
    X_symp = df[symptom_cols].values

    le_disease = LabelEncoder()
    y_disease = le_disease.fit_transform(df["disease"])

    dt = DecisionTreeClassifier(random_state=42, max_depth=15, min_samples_leaf=3)
    dt.fit(X_symp, y_disease)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=20, min_samples_leaf=2, n_jobs=-1)
    rf.fit(X_symp, y_disease)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_symp)
    lr = LogisticRegression(random_state=42, max_iter=2000, multi_class="multinomial", C=5.0)
    lr.fit(X_scaled, y_disease)

    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_scaled, y_disease)

    multi = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42), n_jobs=-1)
    dummy_risk = np.random.randint(0, 3, size=len(y_disease))
    multi_y = np.column_stack([y_disease, dummy_risk])
    multi.fit(X_symp, multi_y)

    y_pred_rf = rf.predict(X_symp)
    y_pred_dt = dt.predict(X_symp)
    y_pred_lr = lr.predict(X_scaled)
    y_pred_knn = knn.predict(X_scaled)

    print(f"\nSymptom-Disease Accuracy (training):")
    print(f"  Random Forest:       {accuracy_score(y_disease, y_pred_rf):.4f}")
    print(f"  Decision Tree:       {accuracy_score(y_disease, y_pred_dt):.4f}")
    print(f"  Logistic Regression: {accuracy_score(y_disease, y_pred_lr):.4f}")
    print(f"  KNN:                 {accuracy_score(y_disease, y_pred_knn):.4f}")

    le_risk = LabelEncoder()
    le_risk.fit(["Low", "Medium", "High"])

    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_disease_model.pkl"))
    joblib.dump(dt, os.path.join(MODEL_DIR, "disease_model.pkl"))
    joblib.dump(lr, os.path.join(MODEL_DIR, "logistic_model.pkl"))
    joblib.dump(knn, os.path.join(MODEL_DIR, "knn_model.pkl"))
    joblib.dump(multi, os.path.join(MODEL_DIR, "multioutput_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(le_disease, os.path.join(MODEL_DIR, "label_encoder_disease.pkl"))
    joblib.dump(le_risk, os.path.join(MODEL_DIR, "label_encoder_risk.pkl"))

    info = {
        "feature_columns": ALL_SYMPTOMS,
        "disease_classes": le_disease.classes_.tolist(),
        "risk_classes": ["Low", "Medium", "High"],
    }
    with open(os.path.join(MODEL_DIR, "models_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nSymptom model saved to: {MODEL_DIR}")
    return info


def load_symptom_models():
    models = {}
    for name in ["disease_model", "rf_disease_model", "risk_model",
                  "logistic_model", "knn_model", "multioutput_model",
                  "scaler", "label_encoder_disease", "label_encoder_risk"]:
        path = os.path.join(MODEL_DIR, f"{name}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    info_path = os.path.join(MODEL_DIR, "models_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            models["models_info"] = json.load(f)
    return models
