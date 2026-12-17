"""Folders, and the conditions (features) used for each disease."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

YES_NO = {0: "No", 1: "Yes"}


def number(label, low, high, step=1, help=None):
    return {"type": "number", "label": label, "min": low, "max": high, "step": step, "help": help}


def choice(label, options):
    return {"type": "choice", "label": label, "options": options}


DISEASES = {
    "diabetes": {"title": "Diabetes", "features": {
        "glucose": number("Glucose (mg/dL)", 40, 300, help="Measured 2 hours after a glucose drink"),
        "bmi": number("BMI (kg/m²)", 12, 70, 0.1),
        "age": number("Age (years)", 18, 100),
        "blood_pressure": number("Lower blood pressure (mm Hg)", 20, 140),
        "pregnancies": number("Number of pregnancies", 0, 20),
    }},
    "heart": {"title": "Heart Disease", "features": {
        "age": number("Age (years)", 18, 100),
        "chest_pain": choice("Chest pain type", {
            0: "No chest pain", 1: "Pain not related to the heart",
            2: "Atypical angina", 3: "Typical angina"}),
        "blood_pressure": number("Upper blood pressure (mm Hg)", 80, 220),
        "cholesterol": number("Total cholesterol (mg/dL)", 100, 600),
        "max_heart_rate": number("Max heart rate in exercise", 60, 220),
        "exercise_angina": choice("Chest pain during exercise", YES_NO),
    }},
    "kidney": {"title": "Kidney Disease", "features": {
        "serum_creatinine": number("Serum creatinine (mg/dL)", 0.2, 80, 0.1),
        "hemoglobin": number("Hemoglobin (g/dL)", 3, 20, 0.1),
        "urine_albumin": choice("Albumin in urine", {
            0: "0 (none)", 1: "1 (lowest)", 2: "2", 3: "3", 4: "4", 5: "5 (highest)"}),
        "blood_pressure": number("Lower blood pressure (mm Hg)", 40, 180),
        "hypertension": choice("High blood pressure (hypertension)", YES_NO),
        "diabetes": choice("Diabetes", YES_NO),
    }},
    "liver": {"title": "Liver Disease", "features": {
        "age": number("Age (years)", 4, 100),
        "total_bilirubin": number("Total bilirubin (mg/dL)", 0.1, 80, 0.1),
        "alt": number("ALT / SGPT (U/L)", 5, 2000),
        "ast": number("AST / SGOT (U/L)", 5, 5000),
        "alkaline_phosphatase": number("Alkaline phosphatase (U/L)", 30, 2200),
        "albumin": number("Albumin (g/dL)", 0.5, 6, 0.1),
    }},
    "stroke": {"title": "Stroke", "features": {
        "age": number("Age (years)", 1, 100),
        "avg_glucose": number("Average glucose (mg/dL)", 50, 300),
        "bmi": number("BMI (kg/m²)", 10, 100, 0.1),
        "hypertension": choice("High blood pressure (hypertension)", YES_NO),
        "heart_disease": choice("Heart disease", YES_NO),
    }},
    "breast_cancer": {"title": "Breast Cancer", "features": {
        "radius": number("Cell nucleus radius (mean)", 5, 30, 0.1),
        "texture": number("Cell nucleus texture (mean)", 8, 40, 0.1),
        "smoothness": number("Cell nucleus smoothness (mean)", 0.05, 0.17, 0.001),
        "concavity": number("Cell nucleus concavity (mean)", 0, 0.45, 0.001),
        "concave_points": number("Cell nucleus concave points (mean)", 0, 0.21, 0.001),
    }},
}
