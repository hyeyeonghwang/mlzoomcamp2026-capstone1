"""Send a sample request to the running service.

Usage: python test_predict.py [URL]   (default http://localhost:9696)
"""
import sys

import requests

url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696").rstrip("/") + "/predict"

patient = {
    "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 34.0, "Smoker": 0,
    "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 0,
    "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
    "GenHlth": 4, "MentHlth": 0, "PhysHlth": 10, "DiffWalk": 1, "Sex": 1,
    "Age": 10, "Education": 4, "Income": 5,
}

resp = requests.post(url, json=patient, timeout=30)
resp.raise_for_status()
print(resp.json())
