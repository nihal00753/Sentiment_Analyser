# Sentiment Analyser

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=flat-square&logo=keras&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-IMDB%2050k-yellow?style=flat-square)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-84.98%25-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

A binary sentiment classifier that determines whether a movie review is **Positive** or **Negative**. Built from scratch using a Bidirectional LSTM trained on the IMDB 50k dataset, with an interactive Streamlit web app for real-time inference.

---

## What Was Built

Most sentiment tools are black boxes — you send text, you get a label. This project builds the full pipeline from scratch: raw text in, trained model out, deployed app ready for inference.

**The problem:** Given any movie review in plain text, predict whether the sentiment is positive or negative — and report how confident the model is.

**The approach:** A Bidirectional LSTM reads each review both forwards and backwards simultaneously. This matters because sentiment often depends on word order and context — the word "bad" means something entirely different in "this movie is bad" versus "I thought it would be bad, but it was amazing." The bidirectional pass gives the model a better chance of capturing that context compared to a standard one-directional RNN.

**The result:** 84.98% accuracy on 25,000 held-out test reviews — a strong baseline for a from-scratch deep learning model with no pretrained embeddings.

---

## Model Architecture

| Layer | Configuration |
|---|---|
| Embedding | Vocab: 10,000 · Output dim: 64 |
| Bidirectional LSTM | 64 units · processes sequence forward and backward |
| Dropout | Rate: 0.4 · prevents overfitting |
| Dense (output) | 1 unit · sigmoid activation |

- **Loss:** Binary Crossentropy
- **Optimizer:** Adam
- **Early Stopping:** patience = 2 on val_loss, restores best weights
- **Dataset:** IMDB 50k — 25,000 train / 25,000 test

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 84.98% |
| Test Loss | 0.3552 |

The model handles clear positive and negative reviews confidently. It struggles with contrast sentences ("I thought it would be bad, but it was amazing") — a known limitation of LSTMs that lack the attention mechanisms transformers use to directly relate distant words. A transformer-based upgrade (DistilBERT) is planned.

---

## Project Structure

```
Sentiment_Analyser/
├── train.ipynb         # Full training pipeline — run this first
├── predict.py          # Reusable inference function used by the app
├── app.py              # Streamlit web app
├── requirements.txt    # Dependencies
└── artifacts/          # Generated after training (not committed)
    ├── tokenizer.pkl
    └── model.keras
```

---

## Run Locally

**1. Clone and install**
```bash
git clone https://github.com/nihal00753/Sentiment_Analyser.git
cd Sentiment_Analyser
pip install -r requirements.txt
```

**2. Train the model**

Open `train.ipynb` in Jupyter and run all cells top to bottom:
```bash
jupyter notebook train.ipynb
```
Training takes 5–10 minutes on CPU. When complete, the `artifacts/` folder will be created with the saved model and tokenizer.


App opens at `http://localhost:8501`.

> Note: the app loads artifacts at startup. Always complete training before running the app.

---

## Known Limitations

- Contrast sentences with negation ("not bad", "I expected it to be terrible but...") can confuse the model because LSTMs process tokens sequentially and can lose earlier context by the end of a long review.
- Sarcasm is not reliably detected.
- Trained on movie reviews only — performance on other domains (product reviews, tweets) will vary.

These are inherent LSTM limitations, not bugs. Transformer models solve most of these by letting every token attend to every other token directly.

---

## Planned Upgrade

Once transformers are covered, this project will be upgraded to use `distilbert-base-uncased-finetuned-sst-2-english` from HuggingFace. Only `train.ipynb` and `predict.py` will change — `app.py` stays untouched since it calls a single `predict_sentiment()` function regardless of the model underneath.
