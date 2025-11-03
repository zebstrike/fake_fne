from sqlalchemy import Column, Integer, Float, JSON, DateTime, func
from .database import base

class Prediction(base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    user_features = Column(JSON)
    prediction = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
