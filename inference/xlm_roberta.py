import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "aurelius2023/xlm-roberta-algerian-misinformation"

LABEL_MAP = {
    "LABEL_0": "FALSE",
    "LABEL_1": "MISLEADING",
    "LABEL_2": "NON-NEWS",
    "LABEL_3": "REAL",
    "LABEL_4": "SATIRE"
}

# Load model once
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()

def predict_xlm_roberta_large(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.cpu().numpy()[0]
    probs = softmax(logits)
    id2label = model.config.id2label
    top_label = id2label[int(np.argmax(probs))]
    return {
        "label": LABEL_MAP.get(top_label, top_label),
        "probabilities": {LABEL_MAP.get(id2label[i], id2label[i]): float(probs[i]) for i in range(len(probs))}
    }
