import os
import sys
import pandas as pd
import joblib
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# 🔥 ADD THIS LINE
sys.path.append(PROJECT_ROOT)

# NOW import works
from src.preprocessing import preprocess_data



MODEL_PATH = os.path.join(PROJECT_ROOT, "Models", "predict_gpa.pkl")
IQR_PATH = os.path.join(PROJECT_ROOT, "Models", "iqr_bounds.pkl")

model = joblib.load(MODEL_PATH)
iqr_bounds = joblib.load(IQR_PATH) if os.path.exists(IQR_PATH) else {}



# ----------------------------
# LOAD MODEL (ONCE)
# ----------------------------
model = joblib.load(MODEL_PATH)


# ----------------------------
# SINGLE PREDICTION
# ----------------------------
def predict(data: dict):
    """
    data: dictionary of user input
    returns: predicted GPA
    """

    # Convert to DataFrame
    df = pd.DataFrame([data])

    # Apply SAME preprocessing (IMPORTANT)
    df = preprocess_data(df, training=False)

    # Predict
    prediction = model.predict(df)[0]

    return round(float(prediction), 2)


# ----------------------------
# BATCH PREDICTION
# ----------------------------
def batch_predict(data_list: list):
    df = pd.DataFrame(data_list)

    df = preprocess_data(df, training=False)

    preds = model.predict(df)

    return [round(float(p), 2) for p in preds]


# def get_feature_importance():


#     preprocessor = model.named_steps["preprocessor"]
#     rf_model = model.named_steps["model"]

    
#     feature_names = preprocessor.get_feature_names_out()

    
#     importances = rf_model.feature_importances_

#     # Create DataFrame
#     feat_imp = pd.DataFrame({
#         "feature": feature_names,
#         "importance": importances
#     })

#     # Sort
#     feat_imp = feat_imp.sort_values(by="importance", ascending=False)

#     return feat_imp


import pandas as pd



# TEST RUN

if __name__ == "__main__":

    sample_input = {

        "gender": "Male",
        "country": "India",
        "university_year": 3,
        "study_hours_per_day": 9,
        "assignment_score": 75,
        "final_exam_score": 80,
        "sleep_hours": 7,
        "mental_stress_level": 3,
        'total_screen_time':8,
        "exam_preparation_days": 10,
        "exercise_hours_per_week": 3,
        "extracurricular_hours_per_week": 2,
        "study_intensity":3
    }
    
    print("Predicted GPA:", predict(sample_input))

    print("\nFeature Importance:\n")

    importance = model.get_feature_importance()
    feat_imp = pd.DataFrame({
    "feature": model.feature_names_,
    "importance": importance
    }).sort_values(by="importance", ascending=False)

    print(feat_imp)
    # print(get_feature_importance().head(12))
    # print("Predicted GPA:", predict(sample_input))