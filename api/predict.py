from http.server import BaseHTTPRequestHandler
import json
import math

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        data = json.loads(post_data)

        age = float(data.get('age', 50))
        sex = float(data.get('sex', 1))
        bp = float(data.get('blood_pressure', 125))
        chol = float(data.get('cholesterol', 200))
        bmi = float(data.get('bmi', 25.0))
        smoker = float(data.get('smoker', 0))
        diabetes = float(data.get('diabetes', 0))
        fam_hist = float(data.get('family_history', 0))
        activity = float(data.get('physical_activity', 2))
        stress = float(data.get('stress_level', 5))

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
        pct = round(prob * 100, 1)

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

        response = {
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
        }

        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(json.dumps(response).encode('utf-8'))

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
