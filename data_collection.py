
import nltk
from nltk.corpus import gutenberg

# Download Gutenberg dataset
nltk.download('gutenberg')

# Extract Hamlet text
data = gutenberg.raw('shakespeare-hamlet.txt')

# Save the text into a file
with open('hamlet.txt', 'w', encoding='utf-8') as file:
    file.write(data)

print("Hamlet dataset downloaded successfully!")
print("Total characters:", len(data))
