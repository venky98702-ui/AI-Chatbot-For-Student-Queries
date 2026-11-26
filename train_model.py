"""
train_model.py
Steps 4-6 of the pipeline:
  4. Vectorize Text  -> TF-IDF
  5. Select Approach  -> NLP-based (intent classification)
  6. Train NLP Model  -> Logistic Regression over TF-IDF features

Run:
    python train_model.py
Produces:
    model.joblib        (trained classifier + vectorizer + label encoder)
    responses.json       (intent -> response mapping, i.e. "response mapping dictionary")
"""

import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

from preprocess import normalize

DATASET_PATH = "dataset.json"
MODEL_PATH = "model.joblib"
RESPONSES_PATH = "responses.json"


def load_dataset(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts, intents = [], []
    responses = {}
    for entry in data:
        intent = entry["intent"]
        responses[intent] = entry["response"]
        for example in entry["examples"]:
            texts.append(normalize(example))
            intents.append(intent)
    return texts, intents, responses


def train():
    texts, intents, responses = load_dataset(DATASET_PATH)

    # Save the response-mapping dictionary (Step: "Response Mapping")
    with open(RESPONSES_PATH, "w", encoding="utf-8") as f:
        json.dump(responses, f, indent=2)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=10)),
    ])

    # Evaluation (Step: "Test & Deploy" -> accuracy check).
    # With only a handful of examples per intent, a single train/test split
    # leaves almost nothing to test on, so we use stratified k-fold
    # cross-validation across the whole dataset instead.
    n_splits = min(3, min(intents.count(i) for i in set(intents)))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(pipeline, texts, intents, cv=cv)
        print("=== Cross-validation accuracy across all intents ===")
        print(f"Fold scores: {[round(s, 2) for s in scores]}")
        print(f"Mean accuracy: {scores.mean():.2f}")

    # Fit the final model on the FULL dataset (standard practice for small,
    # curated intent datasets like this one, so no example goes unused).
    pipeline.fit(texts, intents)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    print(f"Response mapping saved to {RESPONSES_PATH}")


if __name__ == "__main__":
    train()
