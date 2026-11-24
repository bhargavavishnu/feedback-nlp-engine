"""Unit and FastAPI integration tests for Feedback NLP Engine."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from feedback_engine.api import PredictionItem, create_app
from feedback_engine.dataset import assign_weak_topic, discover_complaint_themes
from feedback_engine.preprocess import clean_noise, preprocess_batch


class StubPredictor:
    device = "cpu"

    def predict_batch(self, texts: list[str]) -> list[PredictionItem]:
        cleaned = preprocess_batch(texts)
        results: list[PredictionItem] = []
        for raw, clean in zip(texts, cleaned):
            is_neg = any(w in raw.lower() for w in ("broken", "bad", "terrible", "late", "refund"))
            results.append(
                PredictionItem(
                    sentiment="negative" if is_neg else "positive",
                    confidence=0.95,
                    topic=assign_weak_topic(raw),
                    cleaned_text=clean,
                    latency_ms=1.2,
                )
            )
        return results


def test_preprocessing_preserves_negations_and_strips_html() -> None:
    raw = "<p>Visit https://example.com! The charger did NOT work at all, terrible quality.</p>"
    cleaned_noise = clean_noise(raw)
    assert "https://" not in cleaned_noise
    assert "<p>" not in cleaned_noise

    lemmatized = preprocess_batch([raw])[0]
    assert "not" in lemmatized
    assert "work" in lemmatized


def test_topic_clustering_surfaces_three_themes() -> None:
    samples = [
        "Arrived broken and plastic hinge cracked right out of the box",
        "Shipping package was late and damaged by carrier",
        "Requested a refund from customer support after defect",
        "Size does not fit and charger cable stopped working",
        "Defective product fell apart quickly, poor build quality",
        "Late delivery and torn packaging box arrived wet",
        "Customer service never answered my warranty replacement request",
        "Wrong sizing guide and battery compatibility issue",
        "Cheap material cracked on day one",
    ] * 3
    themes = discover_complaint_themes(samples, n_topics=3)
    assert len(themes) == 3
    assert sum(t["negative_review_count"] for t in themes) == len(samples)


def test_fastapi_integration_endpoints() -> None:
    app = create_app(predictor=StubPredictor())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    single = client.post("/predict", json={"text": "Arrived broken and demanded a refund!"})
    assert single.status_code == 200
    body = single.json()
    assert body["sentiment"] == "negative"
    assert body["confidence"] == 0.95

    batch = client.post(
        "/predict/batch",
        json={"texts": ["Love this monitor, works great!", "Terrible battery, broke quickly."]},
    )
    assert batch.status_code == 200
    bdata = batch.json()
    assert bdata["summary"] == {"total": 2, "positive": 1, "negative": 1}


def test_real_trained_model_if_present() -> None:
    model_dir = Path(__file__).resolve().parents[1] / "artifacts" / "model"
    if not model_dir.exists():
        return
    app = create_app()
    client = TestClient(app)
    res = client.post("/predict", json={"text": "Excellent build quality, arrived early and works flawlessly!"})
    assert res.status_code == 200
    assert res.json()["sentiment"] == "positive"
