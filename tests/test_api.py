from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# Sample customer session
VALID_SESSION = {
    "Administrative": 2,
    "Administrative_Duration": 30.0,
    "Informational": 1,
    "Informational_Duration": 10.0,
    "ProductRelated": 10,
    "ProductRelated_Duration": 250.0,
    "BounceRates": 0.02,
    "ExitRates": 0.05,
    "PageValues": 20.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 1,
    "Region": 1,
    "TrafficType": 6,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model"] == "CatBoost"


def test_predict_valid_session():
    response = client.post("/predict", json=VALID_SESSION)

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "purchase_probability" in result
    assert "decision_threshold" in result
    assert "confidence" in result
    assert "top_behaviours" in result

    assert result["prediction"] in ["Buyer", "Non-Buyer"]
    assert 0 <= result["purchase_probability"] <= 1
    assert 0 <= result["confidence"] <= 1
    assert isinstance(result["top_behaviours"], list)


def test_predict_rejects_invalid_bounce_rate():
    invalid_session = VALID_SESSION.copy()
    invalid_session["BounceRates"] = 1.5

    response = client.post("/predict", json=invalid_session)

    assert response.status_code == 422
