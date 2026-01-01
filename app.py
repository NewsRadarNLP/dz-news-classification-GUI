import streamlit as st

from inference.classical import predict_classical
from inference.transformer import predict_transformer
from inference.neural import predict_neural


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
                if model_family == "Transformer":
                    result = predict_transformer(model_name, text)

        # =====================
        # Output
        # =====================
        st.subheader("Prediction Result")
        st.success(result["label"])

        st.subheader("Confidence Scores")
        st.bar_chart(result["probabilities"])
