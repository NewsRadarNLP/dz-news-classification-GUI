from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import numpy as np

# -------------------------------
# Load Models
# -------------------------------
MODEL_ID = "aurelius2023/xlm-roberta-algerian-misinformation"
MODEL_ID_LARGE = "Rahilgh/model4_2"

# XLM-RoBERTa base
xlmroberta_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
xlmroberta_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
xlmroberta_model.eval()

# XLM-RoBERTa large
xlmrobertalarge_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_LARGE)
xlmrobertalarge_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID_LARGE)
xlmrobertalarge_model.eval()

# -------------------------------
# FastAPI setup
# -------------------------------
app = FastAPI()

class RequestWithModel(BaseModel):
    text: str
    model_name: str  # "xlmroberta" or "xlmroberta_large"

LABEL_MAP = {
    "LABEL_0": "FAKE",
    "LABEL_1": "MISLEADING",
    "LABEL_2": "NON-NEWS",
    "LABEL_3": "REAL",
    "LABEL_4": "SATIRE"
}

# -------------------------------
# Helper function
# -------------------------------
def predict_local(text: str, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.numpy()[0]
    probs = softmax(logits)
    id2label = model.config.id2label
    return {
        "label": LABEL_MAP.get(id2label[int(np.argmax(probs))], id2label[int(np.argmax(probs))]),
        "probabilities": {LABEL_MAP.get(id2label[i], id2label[i]): float(probs[i]) for i in range(len(probs))}
    }

# -------------------------------
# API endpoint
# -------------------------------
@app.post("/predict")
def predict(req: RequestWithModel):
    model_name = req.model_name.lower()
    if model_name == "xlmroberta":
        return predict_local(req.text, xlmroberta_tokenizer, xlmroberta_model)
    elif model_name == "xlmroberta_large":
        return predict_local(req.text, xlmrobertalarge_tokenizer, xlmrobertalarge_model)
    else:
        return {"label": "Error", "probabilities": {}}
