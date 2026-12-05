
import pickle
import matplotlib.pyplot as plt


# Load LSTM training history
with open('training_history.pkl', 'rb') as file:
    lstm_history = pickle.load(file)


# Load GRU training history
with open('training_history_gru.pkl', 'rb') as file:
    gru_history = pickle.load(file)


# Compare training and validation accuracy
plt.figure(figsize=(10, 5))

plt.plot(
    lstm_history['accuracy'],
    label='LSTM Training Accuracy'
)

plt.plot(
    lstm_history['val_accuracy'],
    label='LSTM Validation Accuracy'
)

plt.plot(
    gru_history['accuracy'],
    label='GRU Training Accuracy'
)

plt.plot(
    gru_history['val_accuracy'],
    label='GRU Validation Accuracy'
)

plt.title('LSTM vs GRU - Accuracy Comparison')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()


# Compare training and validation loss
plt.figure(figsize=(10, 5))

plt.plot(
    lstm_history['loss'],
    label='LSTM Training Loss'
)

plt.plot(
    lstm_history['val_loss'],
    label='LSTM Validation Loss'
)

plt.plot(
    gru_history['loss'],
    label='GRU Training Loss'
)

plt.plot(
    gru_history['val_loss'],
    label='GRU Validation Loss'
)

plt.title('LSTM vs GRU - Loss Comparison')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
