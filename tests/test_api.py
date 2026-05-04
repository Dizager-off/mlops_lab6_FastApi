from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Medical Cost Prediction API is running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_predict():
    payload = {
        "age": 19,
        "sex": "female",
        "bmi": 27.9,
        "children": 0,
        "smoker": "yes",
        "region": "southwest"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert "prediction_id" in data
    assert "predicted_charges" in data
    assert isinstance(data["predicted_charges"], float)


def test_predictions_history():
    response = client.get("/predictions")

    assert response.status_code == 200
    assert isinstance(response.json(), list)