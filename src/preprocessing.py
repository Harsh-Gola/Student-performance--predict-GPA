import pandas as pd
import numpy as np
import joblib
import os
from sklearn.utils import resample


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# ----------------------------
# PATHS
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

IQR_PATH = os.path.join(PROJECT_ROOT, "Models", "iqr_bounds.pkl")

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
    
    df = df.drop(columns=[
        "screen_time_hours",
        "social_media_hours",
        "gaming_hours"
    ])

    return df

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
        "AI_tool_usage_hours",
        "gender",
        "country",
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    return df


def balance_gpa_data(df, target_col="GPA", random_state=42):
    """
    Balances imbalanced GPA regression dataset by:
    1. Binning GPA into categories
    2. Oversampling minority bins
    3. Returning a balanced dataframe
    """

    # 1. Create GPA bins
    
    df = df.copy()

    df["gpa_bin"] = pd.cut(
        df[target_col],
        bins=[0, 2.5, 3.2, 3.6, 4.0],
        labels=["low", "mid", "good", "excellent"]
    )

    
    # 2. Split by bins

    low = df[df["gpa_bin"] == "low"]
    mid = df[df["gpa_bin"] == "mid"]
    good = df[df["gpa_bin"] == "good"]
    excellent = df[df["gpa_bin"] == "excellent"]

    
    # 3. Oversample minority classes
    # (match all to "mid" class size)
    
    target_size = len(mid)

    low_up = resample(
        low,
        replace=True,
        n_samples=target_size,
        random_state=random_state
    )

    good_up = resample(
        good,
        replace=True,
        n_samples=target_size,
        random_state=random_state
    )

    excellent_up = resample(
        excellent,
        replace=True,
        n_samples=target_size,
        random_state=random_state
    )

    
    # 4. Combine all
    
    df_balanced = pd.concat([low_up, mid, good_up, excellent_up])

    # 5. Shuffle dataset
    
    df_balanced = df_balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # 6. Drop helper column
    
    df_balanced.drop(columns=["gpa_bin"], inplace=True)

    return df_balanced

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


