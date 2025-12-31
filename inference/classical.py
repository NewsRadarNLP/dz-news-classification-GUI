from inference.classical_lr import predict_classical_lr as predict_lr
from inference.classical_svm import predict_classical_svm as predict_svm

def predict_classical(model_name, text):
    if model_name == "TF-IDF + Logistic Regression":
        return predict_lr(text)

    elif model_name == "TF-IDF + SVM":
        return predict_svm(text)

    else:
        raise ValueError(f"Unknown classical model: {model_name}")
