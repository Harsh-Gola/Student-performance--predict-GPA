import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

IQR_PATH = os.path.join(PROJECT_ROOT, "Models", "iqr_bounds.pkl")

# ----------------------------
# SOURCE FEATURES (must match UI + API)
# ----------------------------
FEATURES = [
    
    "gender",
    "country",
    "university_year",
    "study_hours_per_day",
    "assignment_score",
    "final_exam_score",
    "sleep_hours",
    "mental_stress_level",
    "total_screen_time",
    "score_efficiency",
    "exam_preparation_days",
    "exercise_hours_per_week",
    "extracurricular_hours_per_week",
    
]

# ----------------------------
# LOAD DATA
# ----------------------------
def load_data(path):
    df = pd.read_csv(path)

    # ✅ CREATE ONCE HERE
    df["total_screen_time"] = (
        df["screen_time_hours"] +
        df["social_media_hours"] +
        df["gaming_hours"]
    )
    df["study_intensity"] = df["study_hours_per_day"] / (df["sleep_hours"] + 0.1)

    # ✅ DROP OLD
    df = df.drop(columns=[
        "screen_time_hours",
        "social_media_hours",
        "gaming_hours"
    ])

    return df


# ----------------------------
# FEATURE ENGINEERING
# IMPORTANT: derived first, then drop sources
# ----------------------------
def feature_engineering(df):

    

    
    drop_cols = [
        "age",
        "class_attendance_percent",
        "favorite_AI_tool",
        "major",
        "family_income_level",
        "part_time_job",
        "student_id",
        "internet_quality",
        "note_taking_method",
        "relationship_status",
        "coffee_consumption_per_day",
        "AI_tool_usage_hours"
    ]

    df = df.drop(columns=drop_cols, errors="ignore")


    return df


# ----------------------------
# IQR BOUNDS
# ----------------------------
def compute_iqr_bounds(df, cols):
    bounds = {}

    for col in cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            bounds[col] = {
                "lower": Q1 - 1.5 * IQR,
                "upper": Q3 + 1.5 * IQR
            }

    return bounds


# ----------------------------
# APPLY IQR
# ----------------------------
def apply_iqr_bounds(df, bounds):
    for col, val in bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(val["lower"], val["upper"])
    return df


# ----------------------------
# PREPROCESS PIPELINE
# ----------------------------
def preprocess_data(df, training=False):

    # ----------------------------
    # 1. FEATURE ENGINEERING FIRST
    # ----------------------------
    df = feature_engineering(df)

    # ----------------------------
    # 2. OUTLIER COLUMNS (AFTER ENGINEERING)
    # ----------------------------
    outlier_cols = [
        "study_hours_per_day",
        "sleep_hours",
        "total_screen_time"
    ]

    # ----------------------------
    # 3. IQR HANDLING
    # ----------------------------
    if training:
        bounds = compute_iqr_bounds(df, outlier_cols)
        joblib.dump(bounds, IQR_PATH)
    else:
        bounds = joblib.load(IQR_PATH) if os.path.exists(IQR_PATH) else {}

    df = apply_iqr_bounds(df, bounds)

    return df


# ----------------------------
# SPLIT DATA
# ----------------------------
def split_data(df, target="GPA"):
    X = df.drop(columns=[target])
    y = df[target]

    return train_test_split(X, y, test_size=0.2, random_state=42)


# ----------------------------
# PREPROCESSOR
# ----------------------------
# def build_preprocessor(X):

#     categorical_cols = X.select_dtypes(include=["object"]).columns
#     numerical_cols = X.select_dtypes(exclude=["object"]).columns

#     return ColumnTransformer([
#         ("num", StandardScaler(), numerical_cols),
#         ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols)
#     ])