from typing import List

from pydantic import BaseModel


class PredictRequest(BaseModel):
    pixels: List[List[float]]


class PredictResponse(BaseModel):
    probabilities: List[float]
    predicted_class: str
    predicted_index: int
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
