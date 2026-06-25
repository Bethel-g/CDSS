import pandas as pd
import numpy as np


SYMPTOM_COLS = [
    "fever", "cough", "headache", "fatigue", "chills", "body_ache",
    "nausea", "vomiting", "diarrhea", "chest_pain", "shortness_of_breath",
    "weight_loss", "night_sweats", "frequent_urination", "blurred_vision",
    "increased_thirst", "dizziness", "joint_pain", "abdominal_pain",
    "skin_rash", "loss_of_appetite", "stiff_neck", "confusion",
    "loss_of_taste_smell",
]

NUMERIC_COLS = ["age", "systolic_bp", "diastolic_bp", "bmi", "blood_sugar", "hemoglobin"]


def create_features(df):
    df = df.copy()

    if "symptom_count" not in df.columns:
        df["symptom_count"] = df[SYMPTOM_COLS].sum(axis=1)

    if "bp_ratio" not in df.columns:
        df["bp_ratio"] = df["systolic_bp"] / (df["diastolic_bp"] + 1e-6)

    if "pulse_pressure" not in df.columns:
        df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]

    if "bmi_age" not in df.columns:
        df["bmi_age"] = df["bmi"] * df["age"] / 100

    if "sugar_bp_interaction" not in df.columns:
        df["sugar_bp_interaction"] = df["blood_sugar"] * df["systolic_bp"] / 10000

    if "age_bmi_sugar" not in df.columns:
        df["age_bmi_sugar"] = (df["age"] * df["bmi"]) / (df["blood_sugar"] + 1e-6)

    if "anemia_risk" not in df.columns:
        df["anemia_risk"] = (df["hemoglobin"] < 12).astype(int)

    if "obesity" not in df.columns:
        df["obesity"] = (df["bmi"] >= 30).astype(int)

    if "hypertension_flag" not in df.columns:
        df["hypertension_flag"] = (
            (df["systolic_bp"] >= 140) | (df["diastolic_bp"] >= 90)
        ).astype(int)

    if "hyperglycemia" not in df.columns:
        df["hyperglycemia"] = (df["blood_sugar"] > 126).astype(int)

    if "elderly" not in df.columns:
        df["elderly"] = (df["age"] >= 60).astype(int)

    print(f"Feature engineering complete: {df.shape[1]} columns")
    return df


def get_feature_columns(df, exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = ["disease", "risk_level"]
    return [c for c in df.columns if c not in exclude_cols]
