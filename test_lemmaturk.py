from lemmaturk import Lemmatizer

# Initialize the lemmatizer
lem = Lemmatizer()

# Test cases
words = ["kitaplaştıramadıklarımızdan", "gidiyorum", "kalemlik", "gözlükçü"]

print("-" * 30)
print("Lemmaturk Test Results")
print("-" * 30)

for word in words:
    root = lem.lemmatize(word)
    print(f"{word:<30} -> {root}")
