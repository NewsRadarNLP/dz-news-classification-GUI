# inference/xlm_roberta.py
import requests

# URL of your local FastAPI server
SERVER_URL = "http://127.0.0.1:8000/predict"

# Optional: consistent label mapping (same as server)
LABEL_MAP = {
    "LABEL_0": "FAKE",
    "LABEL_1": "MISLEADING",
    "LABEL_2": "NON-NEWS",
    "LABEL_3": "REAL",
    "LABEL_4": "SATIRE"
}

def predict_xlm_roberta(text: str):
    """
    Sends a POST request to the local FastAPI server (/predict)
    and returns mapped labels and probabilities.
    """
    payload = {
        "text": text,
        "model_name": "xlmroberta"  # this must match your server.py
    }

    try:
        response = requests.post(SERVER_URL, json=payload, timeout=60)
        if response.status_code == 200:
            result = response.json()

            # Map labels to LABEL_MAP if needed
            if "label" in result and "probabilities" in result:
                mapped_probs = {
                    LABEL_MAP.get(k, k): float(v) for k, v in result["probabilities"].items()
                }
                top_label = LABEL_MAP.get(result["label"], result["label"])
                return {
                    "label": top_label,
                    "probabilities": mapped_probs
                }
        return {"label": "Error", "probabilities": {}}

    except Exception as e:
        return {"label": "Error", "probabilities": {}}
