
# Read the Hamlet dataset

with open('hamlet.txt', 'r', encoding='utf-8') as file:
    text = file.read()

# Display basic information
print("Total characters:", len(text))

print("\nFirst 500 characters:\n")
print(text[:500])

print("\nTotal words:", len(text.split()))


# Convert all text to lowercase
text = text.lower()

print("\nFirst 500 characters after preprocessing:\n")
print(repr(text[:500]))

print("\nTotal words:", len(text.split()))
