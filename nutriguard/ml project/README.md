# 🌿 NutriGuard — Child Malnutrition Risk Predictor

A Machine Learning web application that predicts the risk level of child malnutrition for a given country based on WHO/UNICEF data. Built as part of the AIML curriculum at Rajarambapu Institute of Technology (RIT), Islampur.

---

## 👥 Team Members
- Manali Wadkar
- Tuba Waikar
- Shraddha Patil
- Aryan Patil

---

## 📌 About the Project

Child malnutrition is a critical global health issue. This project uses country-level indicators — **Wasting**, **Stunting**, and **Underweight** — from the WHO/UNICEF Joint Malnutrition Estimates (JME) 2021 dataset to train a Random Forest Classifier that predicts whether a country falls under **Low**, **Medium**, or **High** malnutrition risk.

The trained model is integrated into an interactive HTML frontend where users can select a UN Region and World Bank Income Classification to get a risk prediction instantly.

---

## 🧠 ML Model

| Detail     | Value                                       |
|------------|---------------------------------------------|
| Algorithm  | Random Forest Classifier                    |
| Dataset    | WHO/UNICEF JME 2021 (998 records)           |
| Features   | UN Region, World Bank Income Classification |
| Target     | Risk Level (Low / Medium / High)            |
| Accuracy   | **96.81%**                                  |

### Risk Score Formula
```
Risk Score = (Stunting × 0.40) + (Underweight × 0.35) + (Wasting × 0.25)
```
- Low Risk → score < 15
- Medium Risk → score 15–30
- High Risk → score > 30

---

## 🗂️ Project Structure

```
nutriguard/
├── train_model.py              # ML pipeline: load data, train, save model
├── malnutrition_predictor.html # Frontend: interactive risk prediction UI
├── dataset.csv                 # WHO/UNICEF JME 2021 dataset
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Train the Model
```bash
pip install pandas numpy scikit-learn joblib
python train_model.py
```
This will generate:
- `malnutrition_model.pkl` — trained Random Forest model
- `le_region.pkl` — region label encoder
- `le_income.pkl` — income label encoder
- `mappings.json` — label mappings for the frontend

### Step 2 — Open the Frontend
Open `malnutrition_predictor.html` in your browser. Select a region and income classification to get the malnutrition risk prediction.

---

## 🛠️ Tech Stack

- **Python** — ML pipeline
- **scikit-learn** — Random Forest Classifier
- **pandas / numpy** — Data processing
- **HTML / CSS / JavaScript** — Frontend UI
- **joblib** — Model serialization

---

## 📊 Dataset

- **Source:** WHO/UNICEF Joint Malnutrition Estimates (JME) 2021
- **Records:** 998 country-year observations
- **Key columns:** Wasting, Stunting, Underweight, UN Region, World Bank Income Classification

---

## 🏫 Institution

Rajarambapu Institute of Technology (RIT), Islampur  
K.E. Society | B.Tech AIML | 2025–2026
