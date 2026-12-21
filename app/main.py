from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
from catboost import Pool
import joblib
import json
import logging
import time
from pathlib import Path

# --------------------------------
# 1. Load the saved model
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "catboost_final_pipeline.pkl"
CONFIG_PATH = BASE_DIR / "models" / "catboost_model_config.json"

model = joblib.load(MODEL_PATH)
print("Model type:", type(model))
print("Pipeline steps:", model.named_steps.keys())

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

threshold = config["threshold"]

# --------------------------------
# 2. Create FastAPI application
# --------------------------------

app = FastAPI(
    title="E-Commerce Purchase Intent API",
    description="Predict whether an e-commerce visitor is likely to purchase.",
    version="1.0.0"
)
# Configure API logging
logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("purchase_intent_api")


# Log every API request
@app.middleware("http")
async def log_requests(request, call_next):

    start_time = time.time()

    response = await call_next(request)

    duration = round(time.time() - start_time, 4)

    log_data = {
        "method": request.method,
        "endpoint": request.url.path,
        "status_code": response.status_code,
        "processing_time_seconds": duration
    }

    logger.info(json.dumps(log_data))

    return response

# --------------------------------
# 3. Define input data
# --------------------------------

class SessionData(BaseModel):

    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)

    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)

    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)

    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)

    Month: str
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str
    Weekend: bool


# --------------------------------
# 4. Health check endpoint
# --------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "CatBoost"
    }


# --------------------------------
# 5. Purchase prediction endpoint
# --------------------------------

@app.post("/predict")
def predict_purchase(session: SessionData):

    # Convert input into dictionary
    data = session.model_dump()

    # Create engineered features
    total_pages = (
        data["Administrative"]
        + data["Informational"]
        + data["ProductRelated"]
    )

    total_duration = (
        data["Administrative_Duration"]
        + data["Informational_Duration"]
        + data["ProductRelated_Duration"]
    )

    average_time = (
        total_duration / total_pages
        if total_pages > 0 else 0
    )

    data["TotalPagesViewed"] = total_pages
    data["TotalDuration"] = total_duration
    data["AverageTimePerPage"] = average_time

    # Convert into DataFrame
    input_df = pd.DataFrame([data])

    # Predict purchase probability
    probability = float(model.predict_proba(input_df)[0, 1])

    # Apply selected threshold
    prediction = int(probability >= threshold)
    # Explain the prediction using CatBoost SHAP values

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

# Transform the visitor's input
    processed_data = preprocessor.transform(input_df)

# Convert sparse data to dense format if needed
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

# Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

# Create CatBoost Pool
    visitor_pool = Pool(
        data=processed_data,
        feature_names=list(feature_names)
)

# Calculate SHAP contributions
    shap_values = classifier.get_feature_importance(
     visitor_pool,
        type="ShapValues"
)

# Get contributions for this visitor
    visitor_shap = shap_values[0, :-1]

# Find the five strongest contributions
    top_indices = np.argsort(np.abs(visitor_shap))[-5:][::-1]

    top_behaviours = [
        {
            "feature": str(feature_names[i]),
            "contribution": round(float(visitor_shap[i]), 4),
            "direction": (
                "Supports purchase" if visitor_shap[i] > 0
                else "Reduces purchase likelihood"
            )
        }
        for i in top_indices
    ]

    return {
    "prediction": "Buyer" if prediction == 1 else "Non-Buyer",
    "purchase_probability": round(probability, 4),
    "decision_threshold": round(threshold, 4),
    "confidence": round(
        max(probability, 1 - probability), 4
    ),
    "top_behaviours": top_behaviours
}