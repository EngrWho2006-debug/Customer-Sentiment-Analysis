
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.preprocess import clean_text


# ======================================
# 1. LOAD DATASET
# ======================================

DATASET_PATH = "dataset/reviews.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# ======================================
# 2. VALIDATE DATASET
# ======================================

required_columns = {"text", "sentiment"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain text and sentiment columns.")

df = df.dropna(subset=["text", "sentiment"]).copy()

df["text"] = df["text"].apply(clean_text)
df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()

df = df[df["text"].str.len() > 0]

valid_labels = ["positive", "negative", "neutral"]

df = df[df["sentiment"].isin(valid_labels)]

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

if df.empty or df["sentiment"].nunique() != 3:
    raise ValueError("Dataset must contain all three sentiment classes.")

if df["sentiment"].value_counts().min() < 5:
    raise ValueError("At least 5 examples per class are required.")


# ======================================
# 3. SPLIT DATASET
# ======================================

X = df["text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ======================================
# 4. TF-IDF FEATURE EXTRACTION
# ======================================

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=1
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ======================================
# 5. TRAIN MODEL
# ======================================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nModel training completed!")


# ======================================
# 6. MODEL EVALUATION
# ======================================

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        labels=valid_labels,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=valid_labels
    )
)


# ======================================
# 7. SAVE TRAINED MODEL
# ======================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/sentiment_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("\n================================")
print("MODEL SAVED SUCCESSFULLY!")
print("================================")

print("models/sentiment_model.pkl")
print("models/tfidf_vectorizer.pkl")
