# import os
# import joblib

# from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import r2_score
# from sklearn.model_selection import GridSearchCV

# from preprocessing import (
#     load_data,
#     preprocess_data,
#     split_data,
#     build_preprocessor
# )

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# DATA_PATH = os.path.join(PROJECT_ROOT, "data", "st_performance.csv")

# MODEL_DIR = os.path.join(PROJECT_ROOT, "Models")
# MODEL_PATH = os.path.join(MODEL_DIR, "predict_gpa.pkl")


# # ----------------------------
# # MODEL TRAINING (GRID SEARCH)
# # ----------------------------
# def tune_model(X_train, y_train, preprocessor):

#     pipeline = Pipeline([
#         ('preprocessor', preprocessor),
#         ('model', RandomForestRegressor(random_state=42, n_jobs=-1))
#     ])

#     param_grid = {
#         'model__n_estimators': [200, 300],
#         'model__max_depth': [10, 20, None],
#         'model__min_samples_split': [2, 5],
#         'model__min_samples_leaf': [1, 2]
#     }

#     grid = GridSearchCV(
#         pipeline,
#         param_grid,
#         cv=5,
#         n_jobs=-1,
#         verbose=2
#     )

#     grid.fit(X_train, y_train)

#     print("Best Params:", grid.best_params_)
#     return grid.best_estimator_


# # ----------------------------
# # EVALUATION
# # ----------------------------
# def evaluate_model(model, X_test, y_test):
#     y_pred = model.predict(X_test)
#     r2 = r2_score(y_test, y_pred)

#     print("R2 Score:", round(r2, 4))
#     return r2


# # ----------------------------
# # MAIN PIPELINE
# # ----------------------------
# def main():

#     print("🔹 Loading data...")
#     df = load_data(DATA_PATH)

#     print("🔹 Preprocessing...")
#     df = preprocess_data(df, training=True)

#     print("🔹 Splitting data...")
#     X_train, X_test, y_train, y_test = split_data(df)

#     print("🔹 Building preprocessor...")
#     preprocessor = build_preprocessor(X_train)

#     print("🔹 Training model...")
#     model = tune_model(X_train, y_train, preprocessor)

#     print("🔹 Evaluating model...")
#     evaluate_model(model, X_test, y_test)

#     print("🔹 Saving model...")

#     # ✅ create Models folder if not exists
#     os.makedirs(MODEL_DIR, exist_ok=True)

#     # ❌ FIXED BUG: you were saving "Models" instead of model
#     joblib.dump(model, MODEL_PATH)

#     print("✅ Model saved at:", MODEL_PATH)


# if __name__ == "__main__":
#     main()



import os
import joblib
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
import numpy as np 

from preprocessing import load_data, preprocess_data, split_data,balance_gpa_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "st_performance.csv")

MODEL_DIR = os.path.join(PROJECT_ROOT, "Models")
MODEL_PATH = os.path.join(MODEL_DIR, "predict_gpa.pkl")


def train_model(X_train, y_train):

    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

    model = CatBoostRegressor(
        iterations=700,
        depth=8,
        learning_rate=0.03,
        loss_function='RMSE',
        cat_features=cat_cols,
        verbose=100
    )

    model.fit(X_train, y_train)
    return model



def evaluate(model, X_test, y_test):

    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print("\n MODEL PERFORMANCE")
    print("-" * 30)
    print("R2 Score :", round(r2, 4))
    print("MAE      :", round(mae, 4))
    print("RMSE     :", round(rmse, 4))

    


def main():

    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Preprocessing...")
    df = preprocess_data(df, training=True)

    print("Balancing dataset...")
    df = balance_gpa_data(df, target_col="GPA")

    print("Splitting...")
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training CatBoost...")
    model = train_model(X_train, y_train)

    print("Evaluating...")
    evaluate(model, X_test, y_test)

    print("Saving model...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("DONE ✅")


if __name__ == "__main__":
    main()