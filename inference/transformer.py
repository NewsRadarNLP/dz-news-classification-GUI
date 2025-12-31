from inference.mbert import predict_mbert
from inference.dziribert import predict_dziribert
from inference.xlm_roberta import predict_xlm_roberta
from inference.xlm_roberta_large import predict_xlm_roberta_large

def predict_transformer(model_name, text):
    if model_name == "mBERT":
        return predict_mbert(text)

    elif model_name == "DziriBERT":
        return predict_dziribert(text)

    elif model_name == "XLM-RoBERTa":
        return predict_xlm_roberta(text)

    elif model_name == "XLM-RoBERTa-large":
        return predict_xlm_roberta_large(text)

    else:
        raise ValueError(f"Unknown trnasformer model: {model_name}")
