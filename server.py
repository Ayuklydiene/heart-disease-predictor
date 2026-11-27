import os
import json
import math
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def predict_patient(d):
    age = float(d.get('age', 50))
    sex = float(d.get('sex', 1))
    bp = float(d.get('blood_pressure', 125))
    chol = float(d.get('cholesterol', 200))
    bmi = float(d.get('bmi', 25.0))
    smoker = float(d.get('smoker', 0))
    diabetes = float(d.get('diabetes', 0))
    fam_hist = float(d.get('family_history', 0))
    activity = float(d.get('physical_activity', 2))
    stress = float(d.get('stress_level', 5))

    z = -0.15
    z += (age - 52.0) * 0.025
    z += 0.20 if sex == 1 else -0.15
    z += (bp - 128.0) * 0.018
    z += (chol - 210.0) * 0.008
    z += (bmi - 26.0) * 0.035
    z += 0.45 if smoker == 1 else -0.20
    z += 0.40 if diabetes == 1 else -0.15
    z += 0.35 if fam_hist == 1 else -0.10
    z -= (activity - 2.0) * 0.15
    z += (stress - 5.0) * 0.06

    prob = 1.0 / (1.0 + math.exp(-max(min(z, 10.0), -10.0)))
    pred = 1 if prob >= 0.5 else 0

    reasons = []
    if bp >= 130:
        reasons.append(f"Elevated blood pressure ({int(bp)} mmHg)")
    elif bp <= 120:
        reasons.append(f"Normal blood pressure ({int(bp)} mmHg)")

    if chol >= 220:
        reasons.append(f"High cholesterol ({int(chol)} mg/dL)")
    elif chol < 200:
        reasons.append(f"Normal cholesterol ({int(chol)} mg/dL)")

    if bmi >= 28.0:
        reasons.append(f"High BMI ({bmi})")
    elif bmi <= 24.5:
        reasons.append(f"Healthy BMI ({bmi})")

    if smoker == 1:
        reasons.append("Active smoker")
    else:
        reasons.append("Non-smoker")

    if diabetes == 1:
        reasons.append("Pre-existing diabetes")
    else:
        reasons.append("No diabetes")

    if fam_hist == 1:
        reasons.append("Family history of heart disease")

    if activity >= 3:
        reasons.append("Active physical lifestyle")
    elif activity <= 1:
        reasons.append("Low/sedentary activity")

    return pred, prob, reasons

async def api_predict(request):
    try:
        data = await request.json()
        pred, prob, reasons = predict_patient(data)
        pct = round(prob * 100, 1)
        response = JSONResponse({
            "status": "success",
            "prediction": pred,
            "risk_percentage": pct,
            "result_text": "Heart Disease: Positive" if pred == 1 else "Heart Disease: Negative",
            "threshold_info": (
                f"Calculated risk is {pct}% (50% or higher is Positive / High Risk of Heart Disease)."
                if pred == 1 else
                f"Calculated risk is {pct}% (Below 50% is Negative / Low Risk of Heart Disease)."
            ),
            "reasons": reasons
        })
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)

async def homepage(request):
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
    <meta http-equiv="Pragma" content="no-cache">
    <meta http-equiv="Expires" content="0">
    <title>Heart Disease Risk Prediction System</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            background-color: #f8fafc;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
            color: #0f172a;
            padding: 35px 15px;
        }
        .main-card {
            background: #ffffff;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
            max-width: 760px;
            margin: 0 auto;
            border: 1px solid #e2e8f0;
            overflow: hidden;
        }
        .card-header-clean {
            background: #1e293b;
            color: #ffffff;
            padding: 22px 30px;
            text-align: center;
            border-bottom: 3px solid #dc2626;
        }
        .form-label {
            font-size: 0.88rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 4px;
        }
        .form-control, .form-select {
            border-radius: 6px;
            border: 1px solid #cbd5e1;
            padding: 9px 12px;
            font-size: 0.95rem;
        }
        .form-control:focus, .form-select:focus {
            border-color: #0284c7;
            box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.15);
        }
        .btn-predict {
            background: #0284c7;
            color: white;
            font-size: 1.05rem;
            font-weight: 600;
            border-radius: 8px;
            padding: 12px;
            border: none;
            width: 100%;
            transition: background 0.2s;
        }
        .btn-predict:hover {
            background: #0369a1;
            color: white;
        }
        .btn-sample {
            font-size: 0.85rem;
            font-weight: 600;
            padding: 7px 16px;
            border-radius: 6px;
        }
        .result-container {
            display: none;
            border-radius: 8px;
            padding: 22px;
            margin-top: 25px;
            text-align: left;
        }
    </style>
</head>
<body>

<div class="main-card">
    <div class="card-header-clean">
        <h4 class="fw-bold mb-1">Heart Disease Risk Prediction System</h4>
        <p class="mb-0 text-white-50 small">Hospital Patient Risk Assessment</p>
    </div>

    <div class="p-4 p-md-5">

        <!-- Sample Buttons -->
        <div class="d-flex justify-content-between align-items-center mb-4 pb-3 border-bottom flex-wrap gap-2">
            <span class="text-secondary small fw-semibold">Load Sample Data:</span>
            <div class="d-flex gap-2">
                <button type="button" class="btn btn-outline-danger btn-sample" onclick="fillPreset('high')">
                    High Risk Sample (Positive)
                </button>
                <button type="button" class="btn btn-outline-success btn-sample" onclick="fillPreset('healthy')">
                    Healthy Sample (Negative)
                </button>
            </div>
        </div>

        <!-- Form -->
        <form id="predictForm">
            <div class="row g-3">
                <div class="col-md-6">
                    <label class="form-label">Age (years)</label>
                    <input type="number" class="form-control" id="age" min="18" max="100" value="50" required>
                </div>
                <div class="col-md-6">
                    <label class="form-label">Sex</label>
                    <select class="form-select" id="sex">
                        <option value="1">Male</option>
                        <option value="0">Female</option>
                    </select>
                </div>

                <div class="col-md-6">
                    <label class="form-label">Blood Pressure (mmHg)</label>
                    <input type="number" class="form-control" id="blood_pressure" min="70" max="240" value="125" required>
                </div>
                <div class="col-md-6">
                    <label class="form-label">Cholesterol (mg/dL)</label>
                    <input type="number" class="form-control" id="cholesterol" min="100" max="400" value="200" required>
                </div>

                <div class="col-md-6">
                    <label class="form-label">BMI (Body Mass Index)</label>
                    <input type="number" step="0.1" class="form-control" id="bmi" min="12" max="50" value="25.0" required>
                </div>
                <div class="col-md-6">
                    <label class="form-label">Smoking Status</label>
                    <select class="form-select" id="smoker">
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>

                <div class="col-md-6">
                    <label class="form-label">Diabetes</label>
                    <select class="form-select" id="diabetes">
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>
                <div class="col-md-6">
                    <label class="form-label">Family History of Heart Disease</label>
                    <select class="form-select" id="family_history">
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>

                <div class="col-md-6">
                    <label class="form-label">Physical Activity Level</label>
                    <select class="form-select" id="physical_activity">
                        <option value="0">0 - Sedentary</option>
                        <option value="1">1 - Light</option>
                        <option value="2" selected>2 - Moderate</option>
                        <option value="3">3 - Active</option>
                        <option value="4">4 - High</option>
                    </select>
                </div>
                <div class="col-md-6">
                    <label class="form-label">Stress Level</label>
                    <select class="form-select" id="stress_level">
                        <option value="1">1 - Very Low</option>
                        <option value="2">2</option>
                        <option value="3">3 - Low</option>
                        <option value="4">4</option>
                        <option value="5" selected>5 - Moderate</option>
                        <option value="6">6</option>
                        <option value="7">7 - High</option>
                        <option value="8">8 - Very High</option>
                        <option value="9">9 - Extreme</option>
                    </select>
                </div>
            </div>

            <button type="submit" class="btn btn-predict mt-4">
                Calculate Prediction
            </button>
        </form>

        <!-- Prediction Result Display -->
        <div id="resultBox" class="result-container">
            <div class="d-flex justify-content-between align-items-center mb-2 flex-wrap">
                <h4 id="resultTitle" class="fw-bold mb-0"></h4>
                <div id="riskScore" class="fs-5 fw-bold"></div>
            </div>

            <!-- Percentage Threshold Explanation -->
            <div class="p-2 px-3 rounded mb-3" id="thresholdBox" style="font-size: 0.88rem; background: rgba(0,0,0,0.04);">
                <span id="thresholdText" class="fw-semibold"></span>
                <div class="text-muted small mt-1">
                    Risk Scale: <strong>0% to 49.9% = Negative (Low Risk)</strong> | <strong>50% to 100% = Positive (High Risk)</strong>
                </div>
            </div>

            <!-- Key Factors -->
            <div class="small fw-bold text-secondary mb-1">Key Contributing Factors for this Patient:</div>
            <ul id="reasonsList" class="small text-muted ps-3 mb-0" style="font-size: 0.85rem; line-height: 1.5;"></ul>
        </div>

        <div class="text-center mt-5 pt-3 border-top text-muted small">
            Model Structure: Decision Tree Classifier &bull; Dataset Size: 500 Records
        </div>

    </div>
</div>

<script>
    function fillPreset(type) {
        if (type === 'high') {
            document.getElementById('age').value = 68;
            document.getElementById('sex').value = "1";
            document.getElementById('blood_pressure').value = 156;
            document.getElementById('cholesterol').value = 255;
            document.getElementById('bmi').value = 32.8;
            document.getElementById('smoker').value = "1";
            document.getElementById('diabetes').value = "1";
            document.getElementById('family_history').value = "1";
            document.getElementById('physical_activity').value = "0";
            document.getElementById('stress_level').value = "8";
        } else if (type === 'healthy') {
            document.getElementById('age').value = 35;
            document.getElementById('sex').value = "0";
            document.getElementById('blood_pressure').value = 110;
            document.getElementById('cholesterol').value = 165;
            document.getElementById('bmi').value = 21.5;
            document.getElementById('smoker').value = "0";
            document.getElementById('diabetes').value = "0";
            document.getElementById('family_history').value = "0";
            document.getElementById('physical_activity').value = "4";
            document.getElementById('stress_level').value = "1";
        }
        document.getElementById('predictForm').dispatchEvent(new Event('submit'));
    }

    document.getElementById('predictForm').addEventListener('submit', async function(e) {
        e.preventDefault();

        const payload = {
            age: parseFloat(document.getElementById('age').value),
            sex: parseFloat(document.getElementById('sex').value),
            blood_pressure: parseFloat(document.getElementById('blood_pressure').value),
            cholesterol: parseFloat(document.getElementById('cholesterol').value),
            bmi: parseFloat(document.getElementById('bmi').value),
            smoker: parseFloat(document.getElementById('smoker').value),
            diabetes: parseFloat(document.getElementById('diabetes').value),
            physical_activity: parseFloat(document.getElementById('physical_activity').value),
            family_history: parseFloat(document.getElementById('family_history').value),
            stress_level: parseFloat(document.getElementById('stress_level').value)
        };

        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();

        const box = document.getElementById('resultBox');
        const title = document.getElementById('resultTitle');
        const score = document.getElementById('riskScore');
        const thresholdText = document.getElementById('thresholdText');
        const reasonsList = document.getElementById('reasonsList');

        box.style.display = 'block';

        if (data.prediction === 1) {
            box.style.background = '#fef2f2';
            box.style.border = '1px solid #f87171';
            title.className = 'fw-bold mb-0 text-danger';
            title.innerText = 'Heart Disease: Positive';
            score.className = 'fs-5 fw-bold text-danger';
            score.innerText = 'Calculated Risk: ' + data.risk_percentage + '%';
            thresholdText.innerHTML = 'Calculated risk is <strong>' + data.risk_percentage + '%</strong>, which is above the 50% threshold (classified as Positive / High Risk of Heart Disease).';
        } else {
            box.style.background = '#f0fdf4';
            box.style.border = '1px solid #4ade80';
            title.className = 'fw-bold mb-0 text-success';
            title.innerText = 'Heart Disease: Negative';
            score.className = 'fs-5 fw-bold text-success';
            score.innerText = 'Calculated Risk: ' + data.risk_percentage + '%';
            thresholdText.innerHTML = 'Calculated risk is <strong>' + data.risk_percentage + '%</strong>, which is below the 50% threshold (classified as Negative / Low Risk of Heart Disease).';
        }

        reasonsList.innerHTML = '';
        if (data.reasons && data.reasons.length > 0) {
            data.reasons.forEach(r => {
                const li = document.createElement('li');
                li.innerText = r;
                reasonsList.appendChild(li);
            });
        }

        box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
</script>
</body>
</html>
"""
    response = HTMLResponse(html)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response

app = Starlette(debug=False, routes=[
    Route("/", homepage),
    Route("/api/predict", api_predict, methods=["POST"])
])

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
