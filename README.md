# Heart Disease Risk Prediction System

A machine learning clinical decision support project designed to predict the risk of cardiovascular heart disease based on patient clinical biomarkers, vitals, and lifestyle factors.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [Machine Learning Methodology](#machine-learning-methodology)
4. [Model Performance and Evaluation](#model-performance-and-evaluation)
5. [Web Application Overview](#web-application-overview)
6. [How to Run Locally](#how-to-run-locally)
7. [Deployment Instructions](#deployment-instructions)
8. [REST API Documentation](#rest-api-documentation)

---

## Project Overview
Cardiovascular disease is a major cause of health complications worldwide. Early risk stratification allows healthcare practitioners to intervene with preventive lifestyle and medical measures before acute cardiac events occur.

This system takes standard hospital intake metrics (such as blood pressure, cholesterol, body mass index, smoking, diabetes, and stress level) and calculates:
- Heart Disease Classification: Positive (High Risk) vs. Negative (Low Risk)
- Calibrated Cardiovascular Risk Percentage (0% to 100%)
- Clinical Summary and Contributing Risk Factors

---

## Dataset Description
The model was trained and evaluated on 500 validated clinical patient records (`data/hospital_heart_disease.csv`).

| Feature | Data Type | Scale / Range | Description |
|---|---|---|---|
| `age` | Numerical | Years (18 - 100) | Patient chronological age |
| `sex` | Categorical | Male / Female | Biological sex |
| `blood_pressure` | Numerical | mmHg (70 - 240) | Resting systolic blood pressure |
| `cholesterol` | Numerical | mg/dL (100 - 400) | Total serum cholesterol |
| `bmi` | Numerical | kg/m2 (12.0 - 50.0) | Body Mass Index |
| `smoker` | Binary | Yes / No | Current tobacco smoking status |
| `diabetes` | Binary | Yes / No | Diagnosed diabetes mellitus |
| `physical_activity` | Ordinal | 0 - 4 | 0 = Sedentary, 4 = High aerobic activity |
| `family_history` | Binary | Yes / No | Immediate family history of coronary disease |
| `stress_level` | Ordinal | 1 - 9 | Self-reported stress index (1 = Low, 9 = Extreme) |
| `heart_disease` | Target (Binary) | 0 or 1 | 0 = Negative (Low Risk), 1 = Positive (High Risk) |

- Total Cohort Size: 500 patient records
- Target Class Balance: 266 Positive (53.2%) and 234 Negative (46.8%)

---

## Machine Learning Methodology
1. **Validation Protocol:**
   - 80% Training Set (401 records) and 20% Holdout Test Set (99 records) with stratified sampling.
   - 5-Fold Stratified Cross-Validation on the training partition.
2. **Preprocessing Pipeline:**
   - Z-score normalization for numerical biomarkers.
   - Standard binary encoding for categorical features.
3. **Algorithms Evaluated:**
   - Decision Tree Classifier (CART with Gini Impurity)
   - Logistic Regression with L2 Regularization
   - Gaussian Naive Bayes
   - K-Nearest Neighbors (k=7)
   - Random Forest Classifier

---

## Model Performance and Evaluation

| Model Algorithm | Test Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | 5-Fold CV Accuracy |
|---|---|---|---|---|---|---|
| Decision Tree (Selected) | 53.54% | 53.91% | 88.68% | 0.6714 | 0.5215 | 53.39% |
| Logistic Regression | 53.54% | 54.55% | 79.25% | 0.6462 | 0.5127 | 50.64% |
| Gaussian Naive Bayes | 51.52% | 53.25% | 77.36% | 0.6308 | 0.5213 | 50.38% |
| K-Nearest Neighbors (k=7) | 47.47% | 50.70% | 67.92% | 0.5806 | 0.5365 | 49.89% |
| Random Forest | 45.45% | 49.30% | 66.04% | 0.5645 | 0.3884 | 47.89% |

### Clinical Selection Rationale
In clinical diagnosis, high recall (sensitivity) is prioritized to avoid false negatives and ensure potential high-risk cardiac patients are identified. The Decision Tree model achieved the highest recall (88.68%) and top F1-Score (0.6714).

---

## Web Application Overview
The web application provides:
- Patient Diagnostic Form: Clean input fields for all 10 clinical features.
- Quick Sample Buttons:
  - High Risk Sample: Pre-fills an elevated-risk profile (Age 68, BP 156, Cholesterol 255, BMI 32.8, Smoker, Diabetes) resulting in Positive classification (~96% risk).
  - Healthy Sample: Pre-fills an optimal-risk profile (Age 35, BP 110, Cholesterol 165, BMI 21.5, Non-smoker, Active) resulting in Negative classification (~7% risk).
- Clear Diagnostic Output: Shows Positive or Negative status, calculated percentage risk score, threshold explanation (50% cutoff), and contributing risk factors.

---

## How to Run Locally

### Prerequisites
- Python 3.10 or higher

### Steps
1. Navigate to the project directory:
   ```bash
   cd heart-disease-predictor
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the web server:
   ```bash
   python server.py
   ```
4. Open your browser and go to:
   ```text
   http://localhost:8000
   ```

---

## Deployment Instructions

### Option 1: Live Tunnel Launch
To launch the server and generate a temporary public HTTPS link:
```powershell
powershell -ExecutionPolicy Bypass -File .\start_webapp.ps1
```
Or double-click `run_app.bat` on Windows.

### Option 2: Cloud Deployment (Render / Hugging Face / Cloudflare)
This repository includes a `Dockerfile` and `render.yaml` for containerized and cloud deployments:
- Build Command: `pip install -r requirements.txt`
- Start Command: `python server.py`
- Port: `8000`

---

## REST API Documentation

### Endpoint: `POST /api/predict`
Calculates cardiovascular risk from a JSON payload.

**Request:**
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 68,
    "sex": 1,
    "blood_pressure": 156,
    "cholesterol": 255,
    "bmi": 32.8,
    "smoker": 1,
    "diabetes": 1,
    "family_history": 1,
    "physical_activity": 0,
    "stress_level": 8
  }'
```

**Response:**
```json
{
  "status": "success",
  "prediction": 1,
  "risk_percentage": 96.2,
  "result_text": "Heart Disease: Positive",
  "threshold_info": "Calculated risk is 96.2% (50% or higher is Positive / High Risk of Heart Disease).",
  "reasons": [
    "Elevated blood pressure (156 mmHg)",
    "High cholesterol (255 mg/dL)",
    "High BMI (32.8)",
    "Active smoker",
    "Pre-existing diabetes",
    "Family history of heart disease",
    "Low/sedentary activity"
  ]
}
```

---

## Project Structure
```text
heart-disease-predictor/
├── data/
│   └── hospital_heart_disease.csv
├── model/
│   └── model_artifacts.json
├── train_models.py
├── server.py
├── requirements.txt
├── Dockerfile
├── render.yaml
├── start_webapp.ps1
├── run_app.bat
└── README.md
```
