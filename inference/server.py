from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

MODEL_ID = "aurelius2023/xlm-roberta-algerian-misinformation"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    use_safetensors=True,
    device_map="cpu"
)
model.eval()

app = FastAPI()

class Request(BaseModel):
    text: str

@app.post("/predict")
def predict(req: Request):
    inputs = tokenizer(
        req.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits.numpy()[0]
    probs = softmax(logits)

    id2label = model.config.id2label

    return {
        "label": id2label[int(np.argmax(probs))],
        "probabilities": {
            id2label[i]: float(probs[i]) for i in range(len(probs))
        }
    }
