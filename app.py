"""
app.py
------
Streamlit UI for the LSTM Sentiment Analyser.

Run with:
    streamlit run app.py
"""

import streamlit as st
from predict import load_model_and_tokenizer, predict_sentiment

# -- Page config ---------------------------------------------------------------
st.set_page_config(
    page_title="Sentiment Analyser",
    page_icon=None,
    layout="centered",
)

# -- Custom CSS ----------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }

    .result-positive {
        background: linear-gradient(135deg, #0d3320, #145a32);
        border: 1px solid #1e8449;
        border-radius: 12px;
        padding: 24px 28px;
        text-align: center;
    }
    .result-negative {
        background: linear-gradient(135deg, #3b0a0a, #6b1414);
        border: 1px solid #c0392b;
        border-radius: 12px;
        padding: 24px 28px;
        text-align: center;
    }
    .result-label {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin: 0;
    }
    .result-confidence {
        font-size: 1rem;
        opacity: 0.75;
        margin-top: 6px;
    }

    hr { border-color: #1e2130; }
</style>
""", unsafe_allow_html=True)


# -- Load model (cached -- loads only once per session) -----------------------
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model_and_tokenizer()

model, tokenizer = get_model()


# -- Header -------------------------------------------------------------------
st.title("Sentiment Analyser")
st.markdown("---")


# -- Text input ---------------------------------------------------------------
user_input = st.text_area(
    label="Enter a movie review:",
    height=160,
    placeholder="Type or paste a movie review here...",
)

analyse_btn = st.button("Analyse Sentiment", use_container_width=True, type="primary")


# -- Prediction ---------------------------------------------------------------
if analyse_btn:
    text = user_input.strip()

    if not text:
        st.warning("Please enter some text before clicking Analyse.")
    elif len(text.split()) < 3:
        st.warning("Please enter at least a few words for a meaningful prediction.")
    else:
        with st.spinner("Analysing..."):
            result = predict_sentiment(text, model, tokenizer)

        label      = result["label"]
        confidence = result["confidence"]
        score      = result["score"]

        card_class = "result-positive" if label == "Positive" else "result-negative"

        st.markdown(f"""
        <div class="{card_class}">
            <p class="result-label">{label}</p>
            <p class="result-confidence">Confidence: {confidence}%</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        st.markdown("**Confidence breakdown**")
        pos_score = score
        neg_score = 1 - score

        col_a, col_b = st.columns(2)
        col_a.metric("Positive probability", f"{pos_score * 100:.1f}%")
        col_b.metric("Negative probability", f"{neg_score * 100:.1f}%")

        st.progress(pos_score, text="Negative  |  Positive")



