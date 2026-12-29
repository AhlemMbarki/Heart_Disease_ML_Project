"""Smoke test API: lancer après python train_model.py."""
from app import app

def test_health_endpoint():
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"

def test_prediction_endpoint():
    client = app.test_client()
    sample = {
        "Age":45, "Sex":"M", "ChestPainType":"ATA", "RestingBP":130,
        "Cholesterol":230, "FastingBS":0, "RestingECG":"Normal",
        "MaxHR":150, "ExerciseAngina":"N", "Oldpeak":0.0, "ST_Slope":"Up"
    }
    response = client.post("/api/predict", json=sample)
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["prediction"] in [0,1]
    assert 0 <= body["probability_class_1"] <= 1
    print("API test OK :", body)

if __name__ == "__main__":
    test_health_endpoint()
    test_prediction_endpoint()
