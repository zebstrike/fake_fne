# backend/schemas.py
from pydantic import BaseModel
from typing import Dict, Union

class PredictionRequest(BaseModel):
    # allow both strings (like "Male") and numbers (like 29)
    user_features: Dict[str, Union[str, float, int]]

class PredictionResponse(BaseModel):
    prediction: float
