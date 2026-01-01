# inference/xlm_roberta_large.py
import requests

SERVER_URL = "http://127.0.0.1:8000/predict"  # use localhost

LABEL_MAP = {
    "LABEL_0": "FAKE",
    "LABEL_1": "MISLEADING",
    "LABEL_2": "NON-NEWS",
    "LABEL_3": "REAL",
    "LABEL_4": "SATIRE"
}

def predict_xlm_roberta_large(text: str):
    payload = {
        "text": text,
        "model_name": "xlmroberta_large"  # must match FastAPI
    }

    try:
        response = requests.post(SERVER_URL, json=payload, timeout=60)
        if response.status_code == 200:
            result = response.json()
            if "label" in result and "probabilities" in result:
                mapped_probs = {LABEL_MAP.get(k, k): float(v) for k, v in result["probabilities"].items()}
                top_label = LABEL_MAP.get(result["label"], result["label"])
                return {"label": top_label, "probabilities": mapped_probs}
        return {"label": "Error", "probabilities": {}}

    except Exception as e:
        print("Error contacting server:", e)
        return {"label": "Error", "probabilities": {}}
