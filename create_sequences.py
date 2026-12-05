
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical


# Step 1: Read the Hamlet dataset
with open('hamlet.txt', 'r', encoding='utf-8') as file:
    text = file.read()

# Convert text to lowercase
text = text.lower()


# Step 2: Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

word_index = tokenizer.word_index

print("Total unique words:", len(word_index))


# Step 3: Create n-gram sequences
input_sequences = []

for line in text.split('\n'):
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i + 1]
        input_sequences.append(n_gram_sequence)

print("\nTotal input sequences:", len(input_sequences))


# Step 4: Padding sequences
max_sequence_len = max(len(x) for x in input_sequences)

print("\nMaximum sequence length:", max_sequence_len)

input_sequences = pad_sequences(
    input_sequences,
    maxlen=max_sequence_len,
    padding='pre'
)

print("\nShape of padded sequences:", input_sequences.shape)


# Step 5: Separate input features (X) and target (y)
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)


# Step 6: One-hot encode target values
total_words = len(tokenizer.word_index) + 1

y = to_categorical(y, num_classes=total_words)

print("\nTotal vocabulary size:", total_words)
print("Shape of y after one-hot encoding:", y.shape)


# Step 7: Display sample results
print("\nFirst input sequence (X):")
print(X[0])

print("\nFirst target vector (y):")
print(y[0])
