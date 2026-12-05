
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Step 1: Load trained GRU model
model = load_model('next_word_gru.keras')

print("GRU model loaded successfully!")


# Step 2: Load tokenizer
with open('tokenizer_gru.pkl', 'rb') as file:
    tokenizer = pickle.load(file)

print("Tokenizer loaded successfully!")


# Step 3: Get sequence length
max_sequence_len = model.input_shape[1] + 1

print("Maximum sequence length:", max_sequence_len)


# Step 4: Temperature and Top-K sampling
def sample_next_word(predictions, temperature=0.8, top_k=5):

    predictions = predictions.astype('float64').copy()

    # Avoid selecting padding token
    predictions[0] = 0

    # Apply temperature
    predictions = np.log(np.maximum(predictions, 1e-10))
    predictions = predictions / temperature

    # Select top K probable words
    top_indices = np.argsort(predictions)[-top_k:]

    filtered_predictions = np.full_like(
        predictions, -np.inf
    )

    filtered_predictions[top_indices] = predictions[top_indices]

    # Convert scores into probabilities
    probabilities = np.exp(
        filtered_predictions - np.max(filtered_predictions)
    )

    probabilities = probabilities / np.sum(probabilities)

    # Randomly select one word
    next_word_index = np.random.choice(
        len(probabilities),
        p=probabilities
    )

    return next_word_index


# Step 5: Generate text
def generate_text(seed_text, next_words=10,
                  temperature=0.8, top_k=5):

    generated_text = seed_text.lower().strip()

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences(
            [generated_text]
        )[0]

        if len(token_list) == 0:
            print("Please enter words from the trained vocabulary.")
            return seed_text

        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_len - 1,
            padding='pre',
            truncating='pre'
        )

        predictions = model.predict(
            token_list,
            verbose=0
        )[0]

        next_word_index = sample_next_word(
            predictions,
            temperature=temperature,
            top_k=top_k
        )

        output_word = tokenizer.index_word.get(
            next_word_index
        )

        if output_word is None:
            continue

        generated_text += " " + output_word

    return generated_text


# Step 6: Test GRU model only when running this file directly
if __name__ == "__main__":

    input_text = "to be or not"

    result = generate_text(
        seed_text=input_text,
        next_words=10,
        temperature=0.8,
        top_k=5
    )

    print("\nInput text:", input_text)
    print("\nGenerated text:", result)
