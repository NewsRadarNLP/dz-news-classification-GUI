from fastapi import FastAPI
from pydantic import BaseModel
from inference.xlm_roberta_large import predict_xlm_roberta_large
from inference.xlm_roberta import predict_xlm_roberta

app = FastAPI()

class PredictRequest(BaseModel):
    text: str

@app.post("/predict/xlm-large")
def predict_large(req: PredictRequest):
    return predict_xlm_roberta_large(req.text)

@app.post("/predict/xlm-base")
def predict_base(req: PredictRequest):
    return predict_xlm_roberta(req.text)
