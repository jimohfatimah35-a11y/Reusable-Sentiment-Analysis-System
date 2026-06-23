import pandas as pd
import joblib

# Load saved model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Ask user for input
comment = input("Enter Comment: ")

# Convert text into features
comment_vector = vectorizer.transform([comment])

# Predict sentiment
prediction = model.predict(comment_vector)

print("\nPredicted Sentiment:", prediction[0])

print(prediction)
