from tensorflow.keras.preprocessing.text import Tokenizer

# Read the Hamlet dataset
with open('hamlet.txt', 'r', encoding='utf-8') as file:
    text = file.read()

# Convert text to lowercase
text = text.lower()

# Initialize Tokenizer
tokenizer = Tokenizer()

# Fit tokenizer on the text
tokenizer.fit_on_texts([text])

# Get the word index
word_index = tokenizer.word_index

print("Total unique words:", len(word_index))

print("\nFirst 20 word tokens:")
for word, index in list(word_index.items())[:20]:
    print(word, ":", index)