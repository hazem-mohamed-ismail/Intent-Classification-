from contextlib import asynccontextmanager
from pathlib import Path
import csv
import json
from threading import Lock

import joblib
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LABELS = json.loads((ROOT / "data/categories.json").read_text())
NAMES = ("baseline", "minilm", "electra", "distilbert", "bert", "roberta")
lock = Lock()


class EncoderClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(size),
            nn.Dropout(0.1),
            nn.Linear(size, len(LABELS))
        )

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.head(pooled)


def load_predictor(name):
    folder = MODELS / name
    if name == "baseline":
        clf = joblib.load(folder / "classifier.joblib")
        order = [list(clf.classes_).index(label) for label in LABELS]
        return lambda text: clf.predict_proba([text])[0, order]

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if name.endswith("_int8"):
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(folder))
        net = EncoderClassifier(encoder.eval())
        torch.ao.quantization.quantize_dynamic(net.encoder, {nn.Linear}, dtype=torch.qint8, inplace=True)
        net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    else:
        net = EncoderClassifier(AutoModel.from_pretrained(folder, local_files_only=True))
        net.head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu", weights_only=True))
    net.eval()

    @torch.inference_mode()
    def predict_one(text):
        tokens = tokenizer(text, max_length=48, padding="max_length", truncation=True, return_tensors="pt")
        return net(**tokens).softmax(-1)[0].numpy()

    return predict_one


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(2)
    predictors = {}
    scores = {}
    report = ROOT / "docs/results.csv"
    if not report.exists():
        app.state.predictors = {}
        app.state.default = None
        yield
        return
    with report.open(encoding="utf-8") as results:
        for row in csv.DictReader(results):
            scores[row["model"]] = float(row["validation"])
    for name in (*NAMES, *(f"{n}_int8" for n in NAMES[1:])):
        artifact = "classifier.joblib" if name == "baseline" else "weights.pt" if name.endswith("_int8") else "head.pt"
        if not (MODELS / name / artifact).exists():
            continue
        predictors[name] = load_predictor(name)
    candidates = [n for n in NAMES if n in predictors and n in scores]
    app.state.predictors = predictors
    app.state.default = max(candidates, key=scores.get) if candidates else next(iter(predictors), None)
    yield
    predictors.clear()


app = FastAPI(title="Banking77 Intent Classifier", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["null", "http://localhost:8000", "http://127.0.0.1:8000"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid",
                              json_schema_extra={"examples": [{"text": "Where is my new card?"}]})
    text: str = Field(min_length=1, max_length=500, pattern=r"\p{L}")
    model: str | None = Field(default=None, description="Omit to use the validation winner. See /health for available names.")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "frontend/index.html")


@app.get("/health")
def health():
    return {"status": "ok" if app.state.predictors else "unavailable",
            "models": list(app.state.predictors), "default": app.state.default}


@app.post("/predict")
def predict(request: PredictionRequest):
    name = app.state.default if request.model is None else request.model
    if not app.state.predictors:
        raise HTTPException(503, "No trained models found. Run the notebooks and restart.")
    if name not in app.state.predictors:
        raise HTTPException(400, "Choose one of: " + ", ".join(app.state.predictors))
    with lock:
        scores = app.state.predictors[name](" ".join(request.text.split()))
    i = int(scores.argmax())
    return {"label": LABELS[i], "confidence": float(scores[i])}
