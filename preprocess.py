"""
preprocess.py
Step 3 (Clean & Normalize) of the chatbot pipeline.
Removes punctuation/stopwords and normalizes text for consistent vectorization.
"""

import re

# Small built-in stopword list (kept local so the project has no extra
# dependency just for stopword removal).
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "this", "that",
    "these", "those", "do", "does", "did", "doing", "have", "has", "had",
    "having", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "to", "of", "in", "on", "at", "for", "with", "about",
    "as", "by", "from", "up", "down", "out", "off", "over", "under", "again",
    "further", "then", "once", "and", "or", "but", "if", "so", "than",
    "too", "very", "just", "please", "tell", "know"
}


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/extra whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)


def normalize(text: str) -> str:
    """Full pipeline: clean -> remove stopwords."""
    return remove_stopwords(clean_text(text))


if __name__ == "__main__":
    sample = "What is the Eligibility Criteria for Admission?!"
    print("Original :", sample)
    print("Cleaned  :", clean_text(sample))
    print("Normalized:", normalize(sample))
