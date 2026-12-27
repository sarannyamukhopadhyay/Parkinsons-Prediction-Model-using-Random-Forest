import os
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib



BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DATASET_PATH = DATA_DIR / "parkinsons_disease_data.csv"

# Public CSV file matching the columns used by your original questionnaire.
DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "PriyanshuL28/ML_Classification_EDA_ParkinsonsDisease/"
    "main/parkinsons_disease_data.csv"
)

print("=" * 70)
print("       PARKINSON'S DISEASE - AUTOMATIC ML SCREENING SYSTEM")
print("=" * 70)


def download_dataset():
    if DATASET_PATH.exists() and DATASET_PATH.stat().st_size > 1000:
        print(f"✓ Dataset already downloaded: {DATASET_PATH}")
        return

    print("\n[1/5] Downloading the matching clinical tabular CSV...")
    request = urllib.request.Request(
        DATASET_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            content = response.read()

        if len(content) < 1000 or b"PatientID" not in content[:10000]:
            raise ValueError("The downloaded file does not look like the expected CSV.")

        DATASET_PATH.write_bytes(content)
        print(f"✓ Download complete: {len(content):,} bytes")
    except Exception as error:
        raise RuntimeError(
            "Automatic dataset download failed. Check internet connection.\n"
            f"Download error: {error}"
        )


download_dataset()

print("\n[2/5] Loading and validating dataset...")
df = pd.read_csv(DATASET_PATH)

required_columns = [
    "Diagnosis", "Age", "Gender", "Ethnicity", "EducationLevel", "BMI",
    "Smoking", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
    "SleepQuality", "FamilyHistoryParkinsons", "TraumaticBrainInjury",
    "Hypertension", "Diabetes", "Depression", "Stroke", "SystolicBP",
    "DiastolicBP", "CholesterolTotal", "CholesterolLDL", "CholesterolHDL",
    "CholesterolTriglycerides", "UPDRS", "MoCA", "FunctionalAssessment",
    "Tremor", "Rigidity", "Bradykinesia", "PosturalInstability",
    "SpeechProblems", "SleepDisorders", "Constipation"
]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(
        "The downloaded CSV does not match your questionnaire. Missing columns: "
        + ", ".join(missing_columns)
    )

# Remove metadata columns, if present.
df_cleaned = df.drop(
    columns=[c for c in ["PatientID", "DoctorInCharge"] if c in df.columns]
)

target = "Diagnosis"
df_cleaned[target] = pd.to_numeric(df_cleaned[target], errors="coerce")
df_cleaned = df_cleaned.dropna(subset=[target])

X = df_cleaned.drop(columns=[target]).copy()
y = df_cleaned[target].astype(int)

categorical_cols = ["Ethnicity", "EducationLevel"]
numeric_cols = [c for c in X.columns if c not in categorical_cols]

# Ensure questionnaire's encoded categorical values stay numeric/category-compatible.
for col in categorical_cols:
    X[col] = X[col].astype(str)

print(f"✓ Dataset loaded: {len(X):,} records")
print(f"✓ Features: {len(X.columns)}")
print(f"✓ Diagnosis distribution: {y.value_counts().sort_index().to_dict()}")

# Split BEFORE fitting preprocessing/model to avoid test-data leakage.
print("\n[3/5] Splitting dataset: 80% training / 20% testing...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Defaults for optional questionnaire answers come only from training rows.
feature_defaults = X_train[numeric_cols].median(numeric_only=True).to_dict()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_cols,
        ),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

print("\n[4/5] Training Random Forest model...")
model.fit(X_train, y_train)
print("✓ Model training successfully completed!")

print("\n[5/5] Testing model on unseen test data...")
test_predictions = model.predict(X_test)
test_probabilities = model.predict_proba(X_test)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

print("\n" + "=" * 65)
print("                 MODEL TEST PERFORMANCE")
print("=" * 65)
print(f"Training records : {len(X_train)}")
print(f"Testing records  : {len(X_test)}")
print(f"Accuracy         : {accuracy * 100:.2f}%")
print(f"Precision        : {precision * 100:.2f}%")
print(f"Recall           : {recall * 100:.2f}%")
print(f"F1-score         : {f1 * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, test_predictions, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
print("=" * 65)

# Save model and reproducible test outputs.
joblib.dump(model, OUTPUT_DIR / "parkinsons_screening_model.joblib")
metrics = {
    "dataset_rows": int(len(X)),
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
}
(OUTPUT_DIR / "model_metrics.json").write_text(
    json.dumps(metrics, indent=4), encoding="utf-8"
)

test_results = X_test.copy()
test_results["Actual_Diagnosis"] = y_test
test_results["Predicted_Diagnosis"] = test_predictions
test_results.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

print("\n✓ Trained model saved in outputs/")
print("✓ Evaluation metrics saved in outputs/model_metrics.json")
print("✓ Test predictions saved in outputs/test_predictions.csv")
print("\nStarting the live patient questionnaire...\n")


# ==============================================================================
# 2. HELPER FUNCTIONS TO ACCEPT NATURAL LANGUAGE INPUT
# ==============================================================================
def ask_yes_no(prompt: str) -> int:
    """Accepts plain English yes/no answers and converts to 1 or 0."""
    while True:
        ans = input(f"{prompt} (yes/no): ").strip().lower()
        if ans in ["yes", "y", "true", "yeah", "yep"]:
            return 1
        elif ans in ["no", "n", "false", "nope"]:
            return 0
        print("  --> Please answer with 'yes' or 'no'.")


def ask_gender() -> int:
    """Accepts plain language gender."""
    while True:
        ans = input("What is your gender? (male/female): ").strip().lower()
        if ans in ["male", "m", "man"]:
            return 0
        elif ans in ["female", "f", "woman"]:
            return 1
        print("  --> Please type 'male' or 'female'.")


def ask_number(
    prompt: str, min_val: float, max_val: float, default_val: float
) -> float:
    """Accepts plain numbers with an optional default if unknown."""
    while True:
        ans = input(f"{prompt} [Press Enter for default: {default_val:.1f}]: ").strip()
        if ans == "":
            return default_val
        try:
            val = float(ans)
            if min_val <= val <= max_val:
                return val
            print(f"  --> Value must be between {min_val} and {max_val}.")
        except ValueError:
            print("  --> Please enter a valid number or press Enter.")


def ask_education() -> int:
    """Accepts education level in natural words."""
    print("\nWhat is your highest level of education?")
    print("  1) High School / No Degree")
    print("  2) College / Diploma")
    print("  3) Bachelor's Degree")
    print("  4) Master's / Doctorate")
    while True:
        choice = input("Select (1-4): ").strip()
        if choice in ["1", "2", "3", "4"]:
            return int(choice) - 1
        print("  --> Please choose 1, 2, 3, or 4.")


def ask_ethnicity() -> int:
    """Accepts ethnicity in plain words."""
    print("\nWhat is your ethnic background?")
    print("  1) Caucasian / White")
    print("  2) African American / Black")
    print("  3) Asian")
    print("  4) Hispanic / Other")
    while True:
        choice = input("Select (1-4): ").strip()
        if choice in ["1", "2", "3", "4"]:
            return int(choice) - 1
        print("  --> Please choose 1, 2, 3, or 4.")



def conduct_patient_screening():
    print("=" * 65)
    print("      PARKINSON'S DISEASE HEALTH SCREENING QUESTIONNAIRE")
    print("   Please answer the following questions in normal language.")
    print("=" * 65)

    data = {}

    # --- Section A: Demographics ---
    print("\n--- SECTION 1: GENERAL INFORMATION ---")
    data["Age"] = ask_number("What is your age?", 40, 100, 65.0)
    data["Gender"] = ask_gender()
    data["Ethnicity"] = ask_ethnicity()
    data["EducationLevel"] = ask_education()
    data["BMI"] = ask_number(
        "What is your Body Mass Index (BMI)?",
        12.0,
        50.0,
        feature_defaults.get("BMI", 25.0),
    )


    print("\n--- SECTION 2: LIFESTYLE & DAILY HABITS ---")
    data["Smoking"] = ask_yes_no("Do you currently smoke cigarettes?")
    data["AlcoholConsumption"] = ask_number(
        "How many alcoholic drinks do you have per week?", 0, 30, 5.0
    )
    data["PhysicalActivity"] = ask_number(
        "Rate your weekly physical activity level from 0 (none) to 10 (very active)",
        0,
        10,
        5.0,
    )
    data["DietQuality"] = ask_number(
        "Rate your overall diet quality from 0 (unhealthy) to 10 (very balanced)",
        0,
        10,
        6.0,
    )
    data["SleepQuality"] = ask_number(
        "Rate your average sleep quality from 0 (very poor) to 10 (excellent)",
        0,
        10,
        6.0,
    )


    print("\n--- SECTION 3: MEDICAL HISTORY ---")
    data["FamilyHistoryParkinsons"] = ask_yes_no(
        "Does anyone in your immediate family have Parkinson's disease?"
    )
    data["TraumaticBrainInjury"] = ask_yes_no(
        "Have you ever experienced a significant traumatic head injury?"
    )
    data["Hypertension"] = ask_yes_no(
        "Have you been diagnosed with high blood pressure (hypertension)?"
    )
    data["Diabetes"] = ask_yes_no("Have you been diagnosed with diabetes?")
    data["Depression"] = ask_yes_no(
        "Have you been diagnosed with depression or mood disorders?"
    )
    data["Stroke"] = ask_yes_no("Have you ever suffered a stroke?")


    print("\n--- SECTION 4: SYMPTOMS & OBSERVATIONS ---")
    data["Tremor"] = ask_yes_no(
        "Do you experience involuntary shaking or tremors in your hands, arms, or legs?"
    )
    data["Rigidity"] = ask_yes_no(
        "Do you feel noticeable muscle stiffness or tightness when moving?"
    )
    data["Bradykinesia"] = ask_yes_no(
        "Have you noticed unusual slowness in your everyday movements (walking, buttoning clothes)?"
    )
    data["PosturalInstability"] = ask_yes_no(
        "Do you experience frequent balance issues, unsteadiness, or falls?"
    )
    data["SpeechProblems"] = ask_yes_no(
        "Have you noticed changes in your voice (such as speaking softer, slurring, or hoarseness)?"
    )
    data["SleepDisorders"] = ask_yes_no(
        "Do you act out dreams, thrash, or experience severe sleep disruptions?"
    )
    data["Constipation"] = ask_yes_no(
        "Do you experience chronic or frequent constipation?"
    )


    print("\n--- SECTION 5: CLINICAL LAB VALUES (Optional) ---")
    print(
        "If you do not know these lab scores, simply press ENTER to use baseline standards."
    )
    data["SystolicBP"] = ask_number(
        "Systolic Blood Pressure (top number, e.g., 120)",
        80,
        220,
        feature_defaults.get("SystolicBP", 130),
    )
    data["DiastolicBP"] = ask_number(
        "Diastolic Blood Pressure (bottom number, e.g., 80)",
        50,
        130,
        feature_defaults.get("DiastolicBP", 85),
    )
    data["CholesterolTotal"] = ask_number(
        "Total Cholesterol (mg/dL)",
        100,
        350,
        feature_defaults.get("CholesterolTotal", 225.0),
    )
    data["CholesterolLDL"] = ask_number(
        "LDL Cholesterol (mg/dL)",
        40,
        250,
        feature_defaults.get("CholesterolLDL", 125.0),
    )
    data["CholesterolHDL"] = ask_number(
        "HDL Cholesterol (mg/dL)",
        20,
        120,
        feature_defaults.get("CholesterolHDL", 55.0),
    )
    data["CholesterolTriglycerides"] = ask_number(
        "Triglycerides (mg/dL)",
        40,
        500,
        feature_defaults.get("CholesterolTriglycerides", 230.0),
    )
    data["UPDRS"] = ask_number(
        "UPDRS motor score (if tested by a doctor)",
        0,
        200,
        feature_defaults.get("UPDRS", 100.0),
    )
    data["MoCA"] = ask_number(
        "MoCA cognitive test score (0 to 30)",
        0,
        30,
        feature_defaults.get("MoCA", 15.0),
    )
    data["FunctionalAssessment"] = ask_number(
        "Daily Living Functional Assessment score (0 to 10)",
        0,
        10,
        feature_defaults.get("FunctionalAssessment", 5.0),
    )


    patient_df = pd.DataFrame([data])
    for col in categorical_cols:
        patient_df[col] = patient_df[col].astype(str)
    prediction = model.predict(patient_df)[0]
    probability = model.predict_proba(patient_df)[0][1] * 100

    print("\n" + "=" * 65)
    print("                    SCREENING RESULT")
    print("=" * 65)
    if prediction == 1:
        print("RESULT: MODEL INDICATES HIGHER RISK - FURTHER CLINICAL REVIEW NEEDED")
        print(f"Calculated Probability: {probability:.1f}%")
        print("\nExplanation:")
        print("  The model detected key symptom indicators (such as tremors, motor")
        print("  stiffness, balance issues, or clinical scores) that align closely")
        print("  with diagnosed Parkinson's profiles.")
        print("\nRecommendation:")
        print(
            "  Please consult a certified Neurologist for a comprehensive in-person"
        )
        print("  clinical examination and formal motor testing.")
    else:
        print("RESULT: MODEL INDICATES LOWER RISK - THIS DOES NOT RULE OUT PARKINSON'S")
        print(f"Calculated Probability: {probability:.1f}%")
        print("\nExplanation:")
        print("  Your reported signs and medical background do not match typical")
        print("  diagnostic thresholds for Parkinson's disease in this model.")
        print("\nRecommendation:")
        print("  This result cannot rule out Parkinson's. Consult a neurologist if you have concerns.")
    print("=" * 65)
    print("NOTE: Educational screening only; not a medical diagnosis.")


if __name__ == "__main__":
    conduct_patient_screening()
