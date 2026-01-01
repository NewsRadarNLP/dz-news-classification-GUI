import numpy as np
import joblib
import re
import streamlit as st
from huggingface_hub import hf_hub_download
from scipy.special import softmax
from scipy.sparse import hstack, csr_matrix

REPO_ID = "Kenny-lalek/algerian-darija-misinformation-svm"
CLASSES = ['FAKE', 'REAL', 'NON-NEWS', 'MISLEADING', 'SATIRE']


@st.cache_resource
def load_svm_model():
    tfidf = joblib.load(
        hf_hub_download(repo_id=REPO_ID, filename="tfidf_vectorizer.joblib")
    )
    model = joblib.load(
        hf_hub_download(repo_id=REPO_ID, filename="svm_model.joblib")
    )
    scaler = joblib.load(
        hf_hub_download(repo_id=REPO_ID, filename="metadata_scaler.joblib")
    )
    return tfidf, model, scaler


def preprocess(text: str) -> str:
    arabic_diacritics = re.compile("""
        ّ|َ|ً|ُ|ٌ|ِ|ٍ|ْ|ـ
    """, re.VERBOSE)
    text = re.sub(arabic_diacritics, '', str(text))
    return ' '.join(text.split()).strip()


def extract_metadata(text):
    word_count = len(text.split())
    punctuation_chars = ".,!?;:،؛"
    punctuation_count = sum(1 for c in text if c in punctuation_chars)
    punctuation_density = punctuation_count / len(text) if len(text) > 0 else 0
    exclamation_count = text.count('!')
    question_count = text.count('?') + text.count('؟')
    letters = [c for c in text if c.isalpha()]
    all_caps_ratio = sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0
    emoji_count = 0

    return np.array([[word_count, punctuation_density, exclamation_count,
                      question_count, all_caps_ratio, emoji_count]])


def predict_classical_svm(text: str):
    tfidf, model, scaler = load_svm_model()
    text = preprocess(text)

    tfidf_features = tfidf.transform([text])
    metadata = scaler.transform(extract_metadata(text))
    features = hstack([tfidf_features, csr_matrix(metadata)])

    scores = model.decision_function(features)[0]
    probs = softmax(scores)
    label = CLASSES[int(np.argmax(probs))]

    return {
        "label": label,
        "probabilities": {
            CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))
        }
    }
