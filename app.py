import streamlit as st

from inference.classical import predict_classical
from inference.transformer import predict_transformer
from inference.neural import predict_neural
import requests

# Replace with your deployed backend URL
API_URL_LARGE = "http://localhost:8000/predict/xlm-large"  # Or deployed Render/Cloud URL
API_URL_BASE = "http://localhost:8000/predict/xlm-base"  # Or deployed Render/Cloud URL
def predict_xlm_roberta_large_api(text: str):
    response = requests.post(API_URL_LARGE, json={"text": text})
    if response.status_code == 200:
        return response.json()
    else:
        return {"label": "Error", "probabilities": {}}

def predict_xlm_roberta_api(text: str):
    response = requests.post(API_URL_BASE, json={"text": text})
    if response.status_code == 200:
        return response.json()
    else:
        return {"label": "Error", "probabilities": {}}


st.set_page_config(
    page_title="Algerian Fake News Detection",
    layout="wide"
)

st.title("Fake News Detection in Algerian Dialect Media")
st.write(
    "This system analyzes Algerian dialect and mixed-language text "
    "and classifies it into misinformation categories."
)

# =====================
# Sidebar
# =====================
st.sidebar.header("Model Selection")

model_family = st.sidebar.selectbox(
    "Model Family",
    ["Classical", "Neural", "Transformer"]
)

MODEL_OPTIONS = {
    "Classical": [
        "TF-IDF + Logistic Regression",
        "TF-IDF + SVM"
    ],
    "Neural": [
        "CNN",
        "BiLSTM"
    ],
    "Transformer": [
        "DziriBERT",
        "mBERT",
        "XLM-RoBERTa",
        "XLM-RoBERTa-large"
    ]
}

model_name = st.sidebar.selectbox(
    "Model",
    MODEL_OPTIONS[model_family]
)

# =====================
# Input
# =====================
text = st.text_area(
    "Enter text (Algerian dialect / mixed language):",
    height=200
)

# =====================
# Inference
# =====================
if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter text.")
    else:
        with st.spinner("Analyzing..."):

            if model_family == "Classical":
                result = predict_classical(model_name, text)
            elif model_family == "Neural":
                result = predict_neural(model_name, text)

            else:  # Transformer
                if model_name == "XLM-RoBERTa-large":
                    result = predict_xlm_roberta_large_api(text)
                elif model_name == "XLM-RoBERTa":
                    result = predict_xlm_roberta_api(text)
                else:
                    result = predict_transformer(model_name, text)

        # =====================
        # Output
        # =====================
        st.subheader("Prediction Result")
        st.success(result["label"])

        st.subheader("Confidence Scores")
        st.bar_chart(result["probabilities"])
