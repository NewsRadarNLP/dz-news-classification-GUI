from huggingface_hub import hf_hub_download
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

MODEL_ID = "itssmayaaalol/BiLSTM_Fake_News_Classification"
MAX_LEN = 100
CLASS_NAMES = ["FALSE", "MISLEADING", "NON-NEWS", "REAL", "SATIRE"]

# Load model
model_path = hf_hub_download(repo_id=MODEL_ID, filename="M2_2.2_BiLSTM_best.h5")
model = tf.keras.models.load_model(model_path)

# Load tokenizer
tokenizer_file = hf_hub_download(repo_id=MODEL_ID, filename="tokenizer.pkl")
with open(tokenizer_file, "rb") as f:
    tokenizer = pickle.load(f)

# Prediction function
def predict_bilstm(text: str):
    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    probs = model.predict(seq)[0]
    label = CLASS_NAMES[int(np.argmax(probs))]
    return {"label": label, "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(probs))}}
