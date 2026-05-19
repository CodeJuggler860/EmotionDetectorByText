import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 1. Initialize FastAPI App
app = FastAPI(
    title="Emotion Detection NLP API",
    description="A production-ready API that detects emotions from text inputs.",
    version="1.0"
)

# 2. Load your saved Scikit-Learn pipeline
try:
    model_pipeline = joblib.load("emotion_rfc_pipeline.pkl")
except FileNotFoundError:
    raise RuntimeError("Error: 'emotion_rfc_pipeline.pkl' not found. Make sure the file is in the same directory.")

emotion_mapping = {
    0: 'joy', 
    1: 'sadness', 
    2: 'anger', 
    3: 'fear',
    4: 'love',
    5: 'surprise'
}

class TextRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "i feel so incredibly lucky to have found this."
            }
        }

@app.get("/")
def read_root():
    return {"message": "Emotion Detection API is running smoothly."}


@app.post("/predict")
def predict_emotion(request: TextRequest):
    input_text = request.text.strip()
    
    if not input_text:
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")
    
    try:
        # Pass the raw text straight to the pipeline array
        prediction_num = int(model_pipeline.predict([input_text])[0])
        
        # Convert integer back to the string label
        detected_emotion = emotion_mapping.get(prediction_num, "unknown")
        
        # Calculate prediction confidence if the underlying model supports it
        if hasattr(model_pipeline, "predict_proba"):
            probabilities = model_pipeline.predict_proba([input_text])[0]
            confidence = float(np.max(probabilities))
        else:
            confidence = 1.0  # Fallback value
            
        return {
            "success": True,
            "text": input_text,
            "prediction": {
                "emotion_id": prediction_num,
                "label": detected_emotion,
                "confidence": round(confidence, 4)
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")