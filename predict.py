"""
predict.py
----------
Reusable prediction function used by app.py.
Loads the model and tokenizer once, then exposes predict_sentiment().
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN   = 200
ARTIFACTS = "artifacts"

# ── Load artifacts (cached by Streamlit via @st.cache_resource) ──────────────
def load_model_and_tokenizer():
    model = tf.keras.models.load_model(f"{ARTIFACTS}/model.keras")
    with open(f"{ARTIFACTS}/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict_sentiment(text: str, model, tokenizer) -> dict:
    """
    Returns a dict with:
        label      : "Positive" | "Negative"
        confidence : float 0–100
        score      : raw sigmoid output 0–1
    """
    # Tokenize and pad exactly as during training
    seq     = tokenizer.texts_to_sequences([text])
    padded  = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

    score   = float(model.predict(padded, verbose=0)[0][0])
    label   = "Positive" if score >= 0.5 else "Negative"
    confidence = score if score >= 0.5 else 1 - score

    return {
        "label"      : label,
        "confidence" : round(confidence * 100, 2),
        "score"      : round(score, 4),
    }
