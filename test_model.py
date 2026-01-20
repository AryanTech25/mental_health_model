import joblib

# Load trained model
model = joblib.load("stress_model.pkl")

# Test sentences
test_sentences = [
    "I feel very anxious and stressed about my future",
    "I am feeling okay and relaxed today",
    "I feel hopeless and want everything to end",
    "I'm tired but managing things somehow",
    "Life feels meaningless and overwhelming"
]

# Predict
predictions = model.predict(test_sentences)

# Show results
for text, label in zip(test_sentences, predictions):
    print(f"Text: {text}")
    print(f"Predicted Stress Level: {label}")
    print("-" * 50)
