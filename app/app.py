from flask import Flask, request, jsonify, render_template
import os
import sys
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.append(PROJECT_ROOT)

from inference.predict_gpa import predict,model

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index2.html")


@app.route("/predict", methods=["POST"])
def predict_gpa():
    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON received"
            })

        print("\nIncoming Data:\n", data)

        result = predict(data)

        return jsonify({
            "success": True,
            "predicted_gpa": float(result)
        })

    except Exception as e:
        print("\nERROR:\n", traceback.format_exc())

        return jsonify({
            "success": False,
            "error": str(e)
        })

# @app.route("/predict", methods=["POST"])
# def predict_gpa():
#     try:
#         data = request.get_json()

#         result = predict(data)

#         # 🔥 GET FEATURE IMPORTANCE
#         importance = model.get_feature_importance(prettified=True)

#         # convert to JSON
#         features = importance["Feature Id"].tolist()
#         scores = importance["Importances"].tolist()

#         return jsonify({
#             "success": True,
#             "predicted_gpa": float(result),
#             "features": features,
#             "importance": scores
#         })

#     except Exception as e:
#         return jsonify({
#             "success": False,
#             "error": str(e)
#         })

if __name__ == "__main__":
    app.run(debug=True, threaded=True)