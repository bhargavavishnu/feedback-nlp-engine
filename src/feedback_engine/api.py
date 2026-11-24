"""Lightweight FastAPI REST service for real-time sentiment & topic inference."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Protocol

import joblib
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from feedback_engine.preprocess import preprocess_batch

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT_DIR / os.getenv("MODEL_ARTIFACT_DIR", "artifacts/model")
DEFAULT_TOPIC_PATH = ROOT_DIR / "artifacts" / "topic_classifier.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "artifacts" / "metrics.json"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=2, description="Customer review text to classify.")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)


class PredictionItem(BaseModel):
    sentiment: str
    confidence: float
    topic: str
    cleaned_text: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionItem]
    summary: dict[str, int]
    total_latency_ms: float


class PredictorProtocol(Protocol):
    device: str

    def predict_batch(self, texts: list[str]) -> list[PredictionItem]:
        ...


class ModelBundlePredictor:
    """Loads fine-tuned Hugging Face Transformer + scikit-learn topic classifier."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        topic_path: Path = DEFAULT_TOPIC_PATH,
    ) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Fine-tuned model directory not found at '{model_dir}'. Run training first."
            )
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(self.device)
        self.model.eval()
        self.topic_clf = joblib.load(topic_path) if topic_path.exists() else None

    def predict_batch(self, texts: list[str]) -> list[PredictionItem]:
        t0 = time.perf_counter()
        cleaned = preprocess_batch(texts)
        enc = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=160,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        topics = (
            list(self.topic_clf.predict(cleaned))
            if self.topic_clf is not None
            else ["General Feedback"] * len(texts)
        )
        per_item_ms = round(((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1), 2)

        items: list[PredictionItem] = []
        for idx, prob_row in enumerate(probs):
            label_id = int(prob_row.argmax())
            sentiment = self.model.config.id2label.get(label_id, "positive" if label_id == 1 else "negative")
            items.append(
                PredictionItem(
                    sentiment=str(sentiment),
                    confidence=round(float(prob_row[label_id]), 4),
                    topic=str(topics[idx]),
                    cleaned_text=cleaned[idx],
                    latency_ms=per_item_ms,
                )
            )
        return items


def create_app(predictor: PredictorProtocol | None = None) -> FastAPI:
    """App factory supporting dependency injection for fast integration tests."""
    application = FastAPI(
        title="Customer Feedback Sentiment & NLP Analytics API",
        version="0.1.0",
    )
    application.state.predictor = predictor

    def _get_predictor() -> PredictorProtocol:
        if application.state.predictor is None:
            application.state.predictor = ModelBundlePredictor()
        return application.state.predictor

    @application.get("/health")
    def health() -> dict:
        loaded = application.state.predictor is not None or DEFAULT_MODEL_DIR.exists()
        return {
            "status": "ok",
            "model_available": loaded,
            "model_dir": str(DEFAULT_MODEL_DIR),
        }

    @application.post("/predict", response_model=PredictionItem)
    def predict(req: PredictRequest) -> PredictionItem:
        try:
            pred = _get_predictor()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return pred.predict_batch([req.text])[0]

    @application.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
        t0 = time.perf_counter()
        try:
            pred = _get_predictor()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        preds = pred.predict_batch(req.texts)
        pos = sum(1 for p in preds if p.sentiment == "positive")
        neg = len(preds) - pos
        return BatchPredictResponse(
            predictions=preds,
            summary={"total": len(preds), "positive": pos, "negative": neg},
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @application.get("/insights")
    def insights() -> dict:
        if not DEFAULT_METRICS_PATH.exists():
            raise HTTPException(status_code=404, detail="Metrics artifact not generated yet.")
        return json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))

    return application


app = create_app()
