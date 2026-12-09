import os
import sys
import time
import json
import hashlib
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import BaselineCNN  # noqa: E402
from app.preprocessing import preprocess, postprocess, PreprocessingError  # noqa: E402
from app.schemas import PredictRequest, PredictResponse, HealthResponse  # noqa: E402

LAB10_ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = LAB10_ROOT / "baseline.pt"
LOG_PATH = LAB10_ROOT / "logs" / "requests.jsonl"

_model = None


def load_model():
    global _model
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()
    _model = model
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # load once at startup, not per-request
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Fashion-MNIST classifier", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=_model is not None)


def _log_request(pixels, result, latency_ms):
    input_hash = hashlib.sha256(json.dumps(pixels).encode()).hexdigest()[:16]
    flat = [v for row in pixels for v in row]
    mean_pixel = sum(flat) / len(flat)
    entry = {
        "time": time.time(),
        "input_hash": input_hash,
        "input_mean_pixel": mean_pixel,
        "prediction": result["predicted_class"],
        "confidence": result["confidence"],
        "latency_ms": latency_ms,
    }
    try:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # logging must never break a live prediction


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t0 = time.perf_counter()
    try:
        tensor = preprocess(req.pixels)
    except PreprocessingError as e:
        raise HTTPException(status_code=400, detail=str(e))

    with torch.inference_mode():
        logits = _model(tensor)
    result = postprocess(logits)
    latency_ms = (time.perf_counter() - t0) * 1000
    _log_request(req.pixels, result, latency_ms)
    return PredictResponse(**result)
