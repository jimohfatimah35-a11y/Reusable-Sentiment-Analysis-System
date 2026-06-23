import pandas as pd
df = pd.read_csv(r"C:\Users\abdul\OneDrive\Documents\SentimentAnalysisProject\data\dataset.csv")
print(df.head())
print(df.columns)

print(df["label"].value_counts())

print(df["label"].unique())

print(df[df["label"] == "Positive"]["text"].head(20))