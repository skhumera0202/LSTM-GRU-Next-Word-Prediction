
import pickle

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


# Step 1: Read Hamlet dataset
with open('hamlet.txt', 'r', encoding='utf-8') as file:
    text = file.read()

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

input_sequences = pad_sequences(
    input_sequences,
    maxlen=max_sequence_len,
    padding='pre'
)

print("\nShape of padded sequences:", input_sequences.shape)


# Step 5: Separate X and y
X = input_sequences[:, :-1]
y = input_sequences[:, -1]

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)


# Step 6: One-hot encode target values
total_words = len(tokenizer.word_index) + 1

y = to_categorical(y, num_classes=total_words)

print("\nVocabulary size:", total_words)
print("Shape of y after one-hot encoding:", y.shape)


# Step 7: Split training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

print("\nTraining data shape:", X_train.shape)
print("Validation data shape:", X_val.shape)


# Step 8: Build GRU model
model = Sequential()

model.add(Input(shape=(max_sequence_len - 1,)))

model.add(Embedding(
    input_dim=total_words,
    output_dim=100
))

model.add(GRU(150, return_sequences=True))

model.add(Dropout(0.2))

model.add(GRU(100))

model.add(Dense(total_words, activation='softmax'))


# Step 9: Display model summary
model.summary()


# Step 10: Compile model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("\nModel compiled successfully!")


# Step 11: Configure EarlyStopping
early_stopping = EarlyStopping(
    monitor='val_accuracy',
    mode='max',
    patience=5,
    restore_best_weights=True
)


# Step 12: Train model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=64,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)


# Step 13: Save trained model
model.save('next_word_gru.keras')


# Step 14: Save tokenizer
with open('tokenizer_gru.pkl', 'wb') as file:
    pickle.dump(tokenizer, file)


# Step 15: Save training history
with open('training_history_gru.pkl', 'wb') as file:
    pickle.dump(history.history, file)


print("\nGRU model, tokenizer, and training history saved successfully!")
