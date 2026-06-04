"""
Malnutrition Risk Predictor — ML Model
Uses country-level data to train a classifier that predicts risk level.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import json

# ── 1. Load & clean data ──────────────────────────────────────────────────────
df = pd.read_csv("dataset.csv")
df.columns = df.columns.str.strip()

# Keep useful columns
df = df[["United Nations Region", "World Bank Income Classification",
         "Wasting", "Stunting", "Underweight"]].dropna()

# ── 2. Create a composite Risk Score (0–100) from the three indicators ────────
# Weights: Stunting 40%, Underweight 35%, Wasting 25%
df["risk_score"] = (df["Stunting"] * 0.40 +
                    df["Underweight"] * 0.35 +
                    df["Wasting"] * 0.25)

# ── 3. Bin into 3 risk categories ─────────────────────────────────────────────
def label_risk(score):
    if score < 15:
        return "Low Risk"
    elif score < 30:
        return "Medium Risk"
    else:
        return "High Risk"

df["risk_label"] = df["risk_score"].apply(label_risk)

print("Risk distribution:\n", df["risk_label"].value_counts())

# ── 4. Encode categorical features ────────────────────────────────────────────
le_region = LabelEncoder()
le_income = LabelEncoder()

df["region_enc"] = le_region.fit_transform(df["United Nations Region"])
df["income_enc"] = le_income.fit_transform(df["World Bank Income Classification"])

# Features: region + income classification (what user will provide)
X = df[["region_enc", "income_enc"]]
y = df["risk_label"]

# ── 5. Train Random Forest ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred))

# ── 6. Save model + encoders ──────────────────────────────────────────────────
joblib.dump(model, "/home/claude/malnutrition_model.pkl")
joblib.dump(le_region, "/home/claude/le_region.pkl")
joblib.dump(le_income, "/home/claude/le_income.pkl")

# Save label mappings as JSON for the frontend to reference
mappings = {
    "regions": list(le_region.classes_),
    "incomes": list(le_income.classes_),
    "region_map": {r: int(i) for i, r in enumerate(le_region.classes_)},
    "income_map": {inc: int(i) for i, inc in enumerate(le_income.classes_)}
}
with open("/home/claude/mappings.json", "w") as f:
    json.dump(mappings, f, indent=2)

print("\nSaved: malnutrition_model.pkl, le_region.pkl, le_income.pkl, mappings.json")
print("\nRegions:", list(le_region.classes_))
print("Incomes:", list(le_income.classes_))
