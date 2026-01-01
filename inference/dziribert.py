import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import streamlit as st

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "aurelius2023/dziribert-algerian-misinformation"


@st.cache_resource
def load_dziribert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

def predict_dziribert(text: str):
    tokenizer, model = load_dziribert()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits.cpu().numpy()[0]
    probs = softmax(logits)

    # Use the mapping we defined above
    id2label = {0: "FAKE", 1: "REAL", 2: "NON-NEWS", 3: "MISLEADING", 4: "SATIRE"}

    return {
        "label": id2label[int(np.argmax(probs))],
        "probabilities": {
            id2label[i]: float(probs[i]) for i in range(len(probs))
        }
    }
