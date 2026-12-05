
import pickle
import matplotlib.pyplot as plt


# Step 1: Load training history
with open('training_history.pkl', 'rb') as file:
    history = pickle.load(file)


# Step 2: Plot training and validation accuracy
plt.figure(figsize=(10, 5))

plt.plot(history['accuracy'], label='Training Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')

plt.title('LSTM Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.show()


# Step 3: Plot training and validation loss
plt.figure(figsize=(10, 5))

plt.plot(history['loss'], label='Training Loss')
plt.plot(history['val_loss'], label='Validation Loss')

plt.title('LSTM Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.show()
