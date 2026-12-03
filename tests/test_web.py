from fastapi.testclient import TestClient
from feedback_engine.deployment import app


def test_visitor_interface_and_assets():
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200
    assert "Analyze feedback" in page.text
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/app.css").status_code == 200
    assert client.get("/docs").status_code == 200


def test_portfolio_can_submit_reviews_without_allowing_unrelated_origins():
    client = TestClient(app)
    headers = {
        "Origin": "https://ivishnu.kesug.com",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    response = client.options("/predict", headers=headers)
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == headers["Origin"]
    headers["Origin"] = "https://unrelated.example"
    assert client.options("/predict", headers=headers).status_code == 400
