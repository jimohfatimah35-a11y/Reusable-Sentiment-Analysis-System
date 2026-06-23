import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv(r"C:\Users\abdul\OneDrive\Documents\SentimentAnalysisProject\data\dataset.csv")

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()

model.fit(X_train_vec, y_train)

predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

print(model.predict(vectorizer.transform([
    "I support the fee increase because facilities are improving"
])))

print(model.predict(vectorizer.transform([
    "The university announced a new fee structure today"
])))

print(model.predict(vectorizer.transform([
    "School fees are too expensive"
])))

print("\nClassification Report:")

print(df["label"].value_counts(normalize=True))

from sklearn.metrics import confusion_matrix

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))