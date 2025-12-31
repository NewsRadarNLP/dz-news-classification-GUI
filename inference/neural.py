from inference.neural_CNN import predict_cnn
from inference.neural_bilstm import predict_bilstm

def predict_neural(model_name, text):
    if model_name == "CNN":
        return predict_cnn(text)
    if model_name == "BiLSTM":
        return predict_bilstm(text)
    else:
        raise ValueError(f"Unknown neural model: {model_name}")