import pandas as pd
import numpy as np
import joblib
import os
import sys
import re
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
NUBIRA_MODEL_DIR = os.path.join(MODEL_DIR, "nubira")
os.makedirs(NUBIRA_MODEL_DIR, exist_ok=True)

VITAL_COLS = ["age", "temperature", "pulse", "bmi", "oxygen_saturation",
              "blood_pressure_systolic", "blood_pressure_diastolic"]

VITAL_RANGES = {
    "age": (0, 120),
    "temperature": (34.0, 42.0),
    "pulse": (30, 200),
    "bmi": (10, 50),
    "oxygen_saturation": (50, 100),
    "blood_pressure_systolic": (60, 250),
    "blood_pressure_diastolic": (30, 150),
}


def clean_vitals(df):
    df = df.copy()
    for col, (lo, hi) in VITAL_RANGES.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(lo, hi)
    return df


def extract_primary_diagnosis(diag):
    if pd.isna(diag):
        return "Unknown"
    text = str(diag)
    text = text.split("\n")[0]
    text = re.sub(r"^[•\s]+", "", text)
    text = text.split("+")[0]
    text = text.split("  ")[0]
    text = re.sub(r"^\?\s*", "", text)
    text = text.strip()
    if not text:
        return "Unknown"
    return text[:60]


def preprocess_nubira():
    df = pd.read_csv(os.path.join(DATA_DIR, "Nubira_clinical_ai_dataset-Clinical_Data.csv"))
    print(f"Loaded Nubira dataset: {df.shape}")

    df["sex"] = df["sex"].map({"Male": 1, "Female": 0}).fillna(0)

    df = clean_vitals(df)

    df["primary_diag"] = df["diagnosis"].apply(extract_primary_diagnosis)

    diag_counts = df["primary_diag"].value_counts()
    top_diags = diag_counts[diag_counts >= 20].index
    df = df[df["primary_diag"].isin(top_diags)].copy()
    print(f"Kept {len(df)} rows with top diagnoses (≥20 occurrences, {len(top_diags)} classes)")

    df["chief_complaint"] = df["chief_complaint"].fillna("").str.lower()

    vital_features = [c for c in VITAL_COLS if c in df.columns]
    has_vitals = df[vital_features].notna().any(axis=1)
    df = df[has_vitals].copy()
    for col in vital_features:
        df[col] = df[col].fillna(df[col].median())

    print(f"Final rows with vitals: {len(df)}")
    return df


def train_nubira():
    print("=" * 60)
    print("Training Nubira Hospital Model")
    print("=" * 60)

    df = preprocess_nubira()

    vital_features = [c for c in VITAL_COLS if c in df.columns]
    X_vitals = df[vital_features].values

    vectorizer = TfidfVectorizer(max_features=200, stop_words="english")
    X_text = vectorizer.fit_transform(df["chief_complaint"])

    from scipy.sparse import hstack
    X = hstack([X_vitals, X_text])

    le = LabelEncoder()
    y = le.fit_transform(df["primary_diag"])

    scaler = StandardScaler(with_mean=False)
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=20, min_samples_leaf=3, n_jobs=-1)
    rf.fit(X_scaled, y)

    y_pred = rf.predict(X_scaled)
    acc = accuracy_score(y, y_pred)
    print(f"\nNubira Model Accuracy (training): {acc:.4f}")

    joblib.dump(rf, os.path.join(NUBIRA_MODEL_DIR, "nubira_rf.pkl"))
    joblib.dump(scaler, os.path.join(NUBIRA_MODEL_DIR, "nubira_scaler.pkl"))
    joblib.dump(le, os.path.join(NUBIRA_MODEL_DIR, "nubira_label_encoder.pkl"))
    joblib.dump(vectorizer, os.path.join(NUBIRA_MODEL_DIR, "nubira_vectorizer.pkl"))

    info = {
        "vital_features": vital_features,
        "diagnosis_classes": le.classes_.tolist(),
        "nubira_diseases": sorted(df["primary_diag"].unique().tolist()),
    }
    with open(os.path.join(NUBIRA_MODEL_DIR, "nubira_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nNubira model saved to: {NUBIRA_MODEL_DIR}")
    print(f"Top diagnoses:")
    for i, d in enumerate(df["primary_diag"].value_counts().head(20).items()):
        print(f"  {i+1}. {d[0]}: {d[1]}")
    return info


def load_nubira():
    models = {}
    for name in ["nubira_rf", "nubira_scaler", "nubira_label_encoder", "nubira_vectorizer"]:
        path = os.path.join(NUBIRA_MODEL_DIR, f"{name}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    info_path = os.path.join(NUBIRA_MODEL_DIR, "nubira_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            models["nubira_info"] = json.load(f)
    return models


if __name__ == "__main__":
    train_nubira()
