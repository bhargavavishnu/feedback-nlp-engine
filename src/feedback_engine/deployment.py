"""Serve the original API and trained predictor within free CPU memory limits.

Inference is serialized and batches use small groups. Every result is produced
by the original ModelBundlePredictor; no fallback classifier is substituted.
"""
from threading import Lock
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from feedback_engine.api import DEFAULT_MODEL_DIR, ModelBundlePredictor, app

WEB_DIR = Path(__file__).parent / "web"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://ivishnu.kesug.com"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)
app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="web-assets")


@app.get("/", include_in_schema=False)
def visitor_interface():
    return FileResponse(WEB_DIR / "index.html")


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
