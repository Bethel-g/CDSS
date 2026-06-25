import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_data(filepath="data/raw_data.csv"):
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


def clean_data(df):
    df = df.copy()

    df = df.drop_duplicates()

    num_cols = ["age", "systolic_bp", "diastolic_bp", "bmi", "blood_sugar", "hemoglobin"]
    for col in num_cols:
        if col in df.columns:
            lower = df[col].quantile(0.005)
            upper = df[col].quantile(0.995)
            df[col] = df[col].clip(lower, upper)

    print(f"Cleaned data: {len(df)} records remaining")
    return df


def split_data(df, target_cols, test_size=0.2, random_state=42):
    feature_cols = [c for c in df.columns if c not in target_cols]
    X = df[feature_cols]
    y = df[target_cols]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def save_clean_data(df, filepath="data/cleaned_data.csv"):
    df.to_csv(filepath, index=False)
    print(f"Saved cleaned data -> {filepath}")
