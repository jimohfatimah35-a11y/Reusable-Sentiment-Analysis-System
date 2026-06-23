import joblib

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

tests = [
    "I love the new facilities provided by the university",
    "The university announced a new fee structure today",
    "School fees are too expensive",
    "Students are happy with the improvements",
    "The increase is unfair and should be reversed",
    "I am very happy with the improvement in the university",
    "The school has built new laboratories and hostels",
]

for text in tests:

    prediction = model.predict(
        vectorizer.transform([text])
    )[0]

    print(f"\nTEXT: {text}")
    print(f"PREDICTION: {prediction}")
