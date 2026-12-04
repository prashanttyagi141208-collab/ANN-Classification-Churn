from pathlib import Path

import streamlit as st
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.preprocessing.text import text_to_word_sequence


MODEL_PATH = Path(__file__).with_name("simplernn_model.h5")
MAX_LENGTH = 500
OOV_ID = 2


@st.cache_data
def load_word_index():
    return imdb.get_word_index()


@st.cache_resource
def load_sentiment_model():
    return load_model(str(MODEL_PATH))


word_index = load_word_index()
model = load_sentiment_model()


def preprocess_text(text):
    words = text_to_word_sequence(text)
    vocab_size = model.layers[0].input_dim
    encoded_review = []

    for token in words:
        word_id = word_index.get(token)
        if word_id is None or word_id + 3 >= vocab_size:
            encoded_review.append(OOV_ID)
        else:
            encoded_review.append(word_id + 3)

    return sequence.pad_sequences([encoded_review], maxlen=MAX_LENGTH)


def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = float(model.predict(preprocessed_input, verbose=0)[0][0])

    if prediction >= 0.5:
        return "Positive", prediction
    return "Negative", 1.0 - prediction


st.title("Movie Review Sentiment Analysis")
st.write("Enter a movie review to predict its sentiment (Positive or Negative).")
user_input = st.text_area("Enter a movie review:", "")

if st.button("Predict Sentiment"):
    if not user_input.strip():
        st.warning("Please enter a movie review.")
    else:
        sentiment, confidence = predict_sentiment(user_input)
        st.write(f"Predicted sentiment: {sentiment} (Confidence: {confidence:.2f})")
        if sentiment == "Positive":
            st.success("The review is predicted to be positive.")
        else:
            st.info("The review is predicted to be negative.")
