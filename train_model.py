# ─────────────────────────────────────────────────────────
#  train_model.py  —  Sleep Disorder Classifier
#  Run: python train_model.py
# ─────────────────────────────────────────────────────────

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

# ── 1. Load Dataset ──────────────────────────────────────
df = pd.read_csv("sleep_dataset(3).csv")

print("=" * 55)
print("  SLEEP DISORDER — RANDOM FOREST CLASSIFIER")
print("=" * 55)
print(f"\nDataset shape  : {df.shape}")
print("\nClass distribution:")
print(df["Sleep Disorder"].value_counts().to_string())

# ── 2. Encode Categorical Columns ────────────────────────
le_gender   = LabelEncoder()   # Female=0  Male=1
le_activity = LabelEncoder()   # Active=0  Moderate=1  Sedentary=2
le_target   = LabelEncoder()   # Insomnia  No Disorder  Sleep Apnea

df["Gender"]                  = le_gender.fit_transform(df["Gender"])
df["Physical Activity Level"] = le_activity.fit_transform(df["Physical Activity Level"])
df["Sleep Disorder"]          = le_target.fit_transform(df["Sleep Disorder"])

print("\nGender   encoding :", dict(zip(le_gender.classes_,
                                        le_gender.transform(le_gender.classes_))))
print("Activity encoding :", dict(zip(le_activity.classes_,
                                       le_activity.transform(le_activity.classes_))))
print("Target   encoding :", dict(zip(le_target.classes_,
                                       le_target.transform(le_target.classes_))))

# ── 3. Feature / Target Split ────────────────────────────
# Height column is excluded — not collected by the frontend form
FEATURES = [
    "Age",
    "Gender",
    "Weight (kg)",
    "Sleep Duration (hrs)",
    "Sleep Quality (1-10)",
    "Physical Activity Level",
    "Screen Time Before Bed (hrs)",
    "Caffeine Intake (cups/day)",
    "Mental Workload / Working Hours",
    "Stress Level (1-10)"
]

X = df[FEATURES]
y = df["Sleep Disorder"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── 4. Train Random Forest ────────────────────────────────
model = RandomForestClassifier(
    n_estimators      = 200,
    max_depth         = 12,
    min_samples_split = 4,
    min_samples_leaf  = 2,
    class_weight      = "balanced",
    random_state      = 42,
    n_jobs            = -1
)
model.fit(X_train, y_train)
print("\nModel training complete.")

# ── 5. Evaluate ───────────────────────────────────────────
y_pred = model.predict(X_test)

print("\n" + "-" * 55)
print(f"  Test Accuracy : {accuracy_score(y_test, y_pred)*100:.2f}%")
print("-" * 55)

print("\nClassification Report:")
print(classification_report(y_test, y_pred,
                             target_names=le_target.classes_))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(pd.DataFrame(cm,
      index   =[f"Actual: {c}"   for c in le_target.classes_],
      columns =[f"Pred: {c}" for c in le_target.classes_]))

cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"\n5-Fold CV Accuracy : {cv.mean()*100:.2f}% +/- {cv.std()*100:.2f}%")

print("\nFeature Importances (descending):")
imp = sorted(zip(FEATURES, model.feature_importances_),
             key=lambda x: x[1], reverse=True)
for feat, score in imp:
    bar = "#" * int(score * 80)
    print(f"  {feat:<38} {bar}  {score:.4f}")

# ── 6. Save Artifacts ─────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/sleep_model.pkl",  "wb") as f: pickle.dump(model,       f)
with open("model/le_gender.pkl",    "wb") as f: pickle.dump(le_gender,   f)
with open("model/le_activity.pkl",  "wb") as f: pickle.dump(le_activity, f)
with open("model/le_target.pkl",    "wb") as f: pickle.dump(le_target,   f)

print("\nSaved:")
print("  model/sleep_model.pkl")
print("  model/le_gender.pkl")
print("  model/le_activity.pkl")
print("  model/le_target.pkl")
print("\nNext step: python app.py")