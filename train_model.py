import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Load dataset
data = pd.read_csv("data/stress_data.csv")

# Rename columns
data = data.rename(columns={
    "statement": "text",
    "status": "label"
})

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

data["text"] = data["text"].apply(clean_text)

# Normalize labels (VERY IMPORTANT)
data["label"] = data["label"].str.lower()

# Correct label mapping
label_map = {
    "normal": "LOW",
    "stress": "MEDIUM",
    "anxiety": "MEDIUM",
    "bipolar": "MEDIUM",
    "personality disorder": "MEDIUM",
    "depression": "HIGH",
    "suicidal": "HIGH"
}

data["label"] = data["label"].map(label_map)

# Drop missing
data = data.dropna(subset=["text", "label"])

print("Samples after cleaning:", len(data))

X = data["text"]
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=8000,
        ngram_range=(1, 2)
    )),
    ("clf", LogisticRegression(max_iter=1000))
])

# Train
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(model, "stress_model.pkl")
print("Model saved as stress_model.pkl")
