from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Set this to False after saving the trained models into the models folder.
USE_MOCK = True

# These are the model names accepted by the API and their saved folders.
MODEL_NAMES = ("minilm", "distilbert", "bert", "roberta", "electra")
MODEL_ROOT = Path(__file__).resolve().parent.parent / "models"
loaded_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Real models are loaded once when the API starts, not for each request.
    if not USE_MOCK:
        from transformers import pipeline

        for model_name in MODEL_NAMES:
            model_path = MODEL_ROOT / model_name
            if model_path.is_dir():
                loaded_models[model_name] = pipeline(
                    "text-classification", model=str(model_path)
                )
    yield
    loaded_models.clear()


app = FastAPI(title="Banking77 Intent Classifier", lifespan=lifespan)

# Allow the standalone web page to send requests to this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    # Pydantic checks the text length before the prediction endpoint runs.
    text: str = Field(..., min_length=1, max_length=500)
    model: str = "minilm"


@app.get("/health")
def health():
    # In mock mode every supported name is available; real mode lists loaded models.
    models = list(MODEL_NAMES) if USE_MOCK else list(loaded_models)
    return {"status": "ok", "models": models}


@app.post("/predict")
def predict(request: PredictionRequest):
    # Reject misspelled names with a helpful list of accepted choices.
    if request.model not in MODEL_NAMES:
        valid_names = ", ".join(MODEL_NAMES)
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{request.model}'. Valid models: {valid_names}.",
        )

    if USE_MOCK:
        # A fixed example response makes the API usable before models are installed.
        predictions = [
            {"label": "card_arrival", "score": 0.82},
            {"label": "lost_or_stolen_card", "score": 0.11},
            {"label": "card_not_working", "score": 0.04},
        ]
    else:
        # A known model may still be unavailable if its folder was not found at startup.
        if request.model not in loaded_models:
            raise HTTPException(
                status_code=503,
                detail=f"Model '{request.model}' is not loaded. Add its folder under models/ and restart the API.",
            )

        output = loaded_models[request.model](request.text, top_k=3)
        # Transformers can return either a list of predictions or a nested list.
        if output and isinstance(output[0], list):
            output = output[0]
        predictions = [
            {"label": item["label"], "score": float(item["score"])}
            for item in output[:3]
        ]

    return {
        "model": request.model,
        "label": predictions[0]["label"],
        "confidence": predictions[0]["score"],
        "top3": predictions,
    }
