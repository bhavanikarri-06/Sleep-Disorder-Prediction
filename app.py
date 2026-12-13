# ─────────────────────────────────────────────────────────
#  app.py  —  Flask backend for Sleep Disorder Predictor
#
#  FOLDER STRUCTURE expected:
#    your_project/
#    ├── app.py
#    ├── train_model.py
#    ├── sleep_disorder_dataset.csv
#    ├── model/
#    │   ├── sleep_model.pkl
#    │   ├── le_gender.pkl
#    │   ├── le_activity.pkl
#    │   └── le_target.pkl
#    └── templates/
#        └── index.html        ← paste your existing HTML here
#
#  Run:  python app.py
#  Open: http://127.0.0.1:5000
# ─────────────────────────────────────────────────────────

import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Load saved artifacts ──────────────────────────────────
with open("model/sleep_model.pkl",  "rb") as f: model       = pickle.load(f)
with open("model/le_gender.pkl",    "rb") as f: le_gender   = pickle.load(f)
with open("model/le_activity.pkl",  "rb") as f: le_activity = pickle.load(f)
with open("model/le_target.pkl",    "rb") as f: le_target   = pickle.load(f)

# Mapping from frontend radio values → encoder strings
# Gender  : frontend sends "0" (Female) or "1" (Male)
GENDER_MAP = {"0": "Female", "1": "Male"}

# Activity: frontend sends "2" (Active), "1" (Moderate), "0" (Sedentary)
ACTIVITY_MAP = {"2": "Active", "1": "Moderate", "0": "Sedentary"}


# ── Routes ────────────────────────────────────────────────
@app.route("/")
def index():
    # Serves templates/index.html  (your existing HTML file)
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expected JSON body from the frontend:
    {
        "age"      : 28,
        "gender"   : "0",          // "0"=Female "1"=Male
        "weight"   : 72,
        "sleep_dur": 6.5,
        "sleep_q"  : 7,
        "activity" : "2",          // "2"=Active "1"=Moderate "0"=Sedentary
        "screen"   : 2,
        "caffeine" : 1,
        "workload" : 8,
        "stress"   : 4
    }

    Returns JSON:
    {
        "prediction"   : "No Disorder",
        "confidence"   : 91.50,
        "probabilities": {
            "No Disorder" : 91.50,
            "Insomnia"    :  5.25,
            "Sleep Apnea" :  3.25
        }
    }
    """
    try:
        data = request.get_json(force=True)

        # ── Validate required fields ──────────────────────
        required = ["age", "gender", "weight", "sleep_dur",
                    "sleep_q", "activity", "screen", "caffeine",
                    "workload", "stress"]
        missing = [k for k in required if k not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400

        # ── Encode categoricals ───────────────────────────
        gender_str   = GENDER_MAP.get(str(data["gender"]))
        activity_str = ACTIVITY_MAP.get(str(data["activity"]))

        if gender_str is None:
            return jsonify({"error": "Invalid gender value. Use '0' or '1'."}), 400
        if activity_str is None:
            return jsonify({"error": "Invalid activity value. Use '0', '1', or '2'."}), 400

        gender_enc   = int(le_gender.transform([gender_str])[0])
        activity_enc = int(le_activity.transform([activity_str])[0])

        # ── Build feature vector ──────────────────────────
        # Order must match FEATURES list used during training:
        # Age, Gender, Weight, Sleep Duration, Sleep Quality,
        # Physical Activity Level, Screen Time, Caffeine,
        # Mental Workload, Stress Level
        features = np.array([[
            float(data["age"]),
            gender_enc,
            float(data["weight"]),
            float(data["sleep_dur"]),
            float(data["sleep_q"]),
            activity_enc,
            float(data["screen"]),
            float(data["caffeine"]),
            float(data["workload"]),
            float(data["stress"])
        ]])

        # ── Predict ───────────────────────────────────────
        pred_idx   = int(model.predict(features)[0])
        pred_proba = model.predict_proba(features)[0]
        prediction = le_target.inverse_transform([pred_idx])[0]
        confidence = round(float(pred_proba[pred_idx]) * 100, 2)

        # Build full probability dict for the result page bars
        probabilities = {
            le_target.inverse_transform([i])[0]: round(float(p) * 100, 2)
            for i, p in enumerate(pred_proba)
        }

        return jsonify({
            "prediction"   : prediction,
            "confidence"   : confidence,
            "probabilities": probabilities
        })

    except ValueError as ve:
        return jsonify({"error": f"Value error: {str(ve)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# ── Run ───────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)