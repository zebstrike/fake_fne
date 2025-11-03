from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from . import models, schemas, database
from joblib import load
import numpy as np
import pandas as pd
import os
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.dialects.sqlite import JSON
from fastapi.responses import JSONResponse
import json

# Ensure all tables exist
models.base.metadata.create_all(bind=database.engine)

app = FastAPI(title="Ad Click Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify "http://127.0.0.1:5500" etc.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load trained XGBoost model
model_path = os.path.join(os.getcwd(), "model", "xgb_best_model.joblib")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model not found at: {model_path}")

model = load(model_path)


@app.get("/", response_class=FileResponse)
async def serve_frontend():
    return FileResponse("frontend.html")




def get_db():
    db = database.sessionLocal()
    try:
        yield db
    finally:
        db.close()



# --- Encoding Maps ---
encoding_maps = {
    "gender": {"Female": 0, "Male": 1, "Non-Binary": 2, "nan": 3},
    "device_type": {"Desktop": 0, "Mobile": 1, "Tablet": 2, "nan": 3},
    "ad_position": {"Bottom": 0, "Side": 1, "Top": 2, "nan": 3},
    "browsing_history": {
        "Education": 0, "Entertainment": 1, "News": 2, "Shopping": 3,
        "Social Media": 4, "nan": 5
    },
    "time_of_day": {"Afternoon": 0, "Evening": 1, "Morning": 2, "Night": 3, "nan": 4}
}

def encode_features(features: dict) -> dict:
    encoded = features.copy()
    for key, mapping in encoding_maps.items():
        if key in encoded:
            val = str(encoded[key]).strip().title()  # normalize capitalization

            # Try to find a case-insensitive match
            matched_key = None
            for k in mapping.keys():
                if k.lower() == val.lower():
                    matched_key = k
                    break

            # Safely pick the code — no Pylance warning
            if matched_key is not None and matched_key in mapping:
                encoded[key] = mapping[matched_key]
            else:
                encoded[key] = mapping["nan"]
    return encoded



@app.post("/predict", response_model=schemas.PredictionResponse)
def predict(request: schemas.PredictionRequest, db: Session = Depends(get_db)):
    try:
        # --- Extract incoming features ---
        user_features = request.user_features

        # --- Encode categorical values ---
        encoded_features = encode_features(user_features)

        # --- Create DataFrame for model ---
        df = pd.DataFrame([encoded_features])

        # --- Run model prediction ---
        prediction_prob = model.predict_proba(df)[0][1]
        prediction = float(prediction_prob)

        # --- Save prediction result ---
        new_pred = models.Prediction(
            user_features=user_features,  # store original (human-readable)
            prediction=prediction
        )
        db.add(new_pred)
        db.commit()
        db.refresh(new_pred)

        return {"prediction": prediction}

    except Exception as e:
        import traceback
        print("❌ Prediction error:", e)
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/latest")
def get_latest_predictions(db: Session = Depends(get_db)):
    try:
        records = db.query(models.Prediction).order_by(models.Prediction.id.desc()).limit(5).all()
        results = []

        for r in records:
            # Ensure user_features is a dict
            if isinstance(r.user_features, str):
                try:
                    user_data = json.loads(r.user_features)
                except json.JSONDecodeError:
                    user_data = {}
            elif isinstance(r.user_features, dict):
                user_data = r.user_features
            else:
                user_data = {}

            # ✅ Pylance-safe version — guarantees dict unpack works
            merged_data = dict(user_data)
            merged_data["prediction"] = r.prediction
            results.append(merged_data)

        return JSONResponse(content=results)

    except Exception as e:
        print("❌ Error fetching latest predictions:", e)
        raise HTTPException(status_code=500, detail=str(e))
