"""Serve the original API and trained predictor within free CPU memory limits.

Inference is serialized and batches use small groups. Every result is produced
by the original ModelBundlePredictor; no fallback classifier is substituted.
"""
from threading import Lock

from feedback_engine.api import DEFAULT_MODEL_DIR, ModelBundlePredictor, app


class SerializedPredictor:
    def __init__(self, model: ModelBundlePredictor) -> None:
        self.model = model
        self.device = model.device
        self.lock = Lock()

    def predict_batch(self, texts: list[str]):
        with self.lock:
            results = []
            for offset in range(0, len(texts), 4):
                results.extend(self.model.predict_batch(texts[offset:offset + 4]))
            return results


@app.on_event("startup")
def load_trained_model_before_serving() -> None:
    if DEFAULT_MODEL_DIR.is_dir():
        app.state.predictor = SerializedPredictor(ModelBundlePredictor())
