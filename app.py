
import streamlit as st

from predict import generate_text as generate_lstm_text
from predict_gru import generate_text as generate_gru_text


# Page configuration
st.set_page_config(
    page_title="LSTM & GRU Next Word Prediction",
    page_icon="✍️",
    layout="centered"
)


# Application title
st.title("LSTM & GRU Next Word Prediction")

st.write(
    "Generate the next words using trained "
    "LSTM and GRU deep learning models."
)


# Select model
st.subheader("Choose Your Model")

model_choice = st.selectbox(
    "Select a model",
    ["LSTM", "GRU"]
)


# User input
st.subheader("Enter Your Text")

input_text = st.text_area(
    "Starting sentence",
    placeholder="Example: To be or not",
    height=120
)


# Number of words
next_words = st.slider(
    "Number of words to generate",
    min_value=1,
    max_value=50,
    value=10
)


# Temperature
temperature = st.slider(
    "Temperature",
    min_value=0.2,
    max_value=1.5,
    value=0.8,
    step=0.1,
    help="Controls randomness in word selection."
)


# Top-K
top_k = st.slider(
    "Top-K",
    min_value=1,
    max_value=20,
    value=5,
    help="Selects the next word from the K most probable words."
)


# Generate button
if st.button("Generate Text", type="primary"):

    if input_text.strip():

        with st.spinner(f"Generating text using {model_choice}..."):

            if model_choice == "LSTM":

                generated_text = generate_lstm_text(
                    seed_text=input_text,
                    next_words=next_words,
                    temperature=temperature,
                    top_k=top_k
                )

            else:

                generated_text = generate_gru_text(
                    seed_text=input_text,
                    next_words=next_words,
                    temperature=temperature,
                    top_k=top_k
                )

        st.subheader(f"Generated Text - {model_choice}")

        st.success(generated_text)

    else:
        st.warning("Please enter some text first.")


# Footer
st.markdown("---")

st.caption(
    "Powered by LSTM & GRU | Shakespeare's Hamlet Dataset"
)
