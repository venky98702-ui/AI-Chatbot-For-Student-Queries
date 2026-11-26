# AI Chatbot for Student Queries — Minor Project

An NLP-based chatbot that answers student questions about **admissions,
courses, fees, internships, and placements**, built following the pipeline
in the project brief: clean & normalize → TF-IDF vectorize → train an
intent-classification model → map intents to responses → serve via an API
and web interface.

## What's in this folder

| File | Purpose |
|---|---|
| `dataset.json` | Self-created FAQ dataset: 25 intents across the 5 domains, each with several example phrasings and one mapped response. |
| `preprocess.py` | Step 3 — cleaning & stopword removal / normalization. |
| `train_model.py` | Steps 4–6 — TF-IDF vectorization + Logistic Regression intent classifier. Saves `model.joblib` and `responses.json` (the response-mapping dictionary). |
| `chatbot.py` | Loads the trained model and answers a query; includes a command-line chat loop. |
| `app.py` | Step "API Integration" — a Flask API (`POST /chat`) so a web/mobile front end can call the bot. |
| `requirements.txt` | Python dependencies. |
| `demo.html` | **Live, self-contained demo** — a browser-only version of the same idea (tokenizing → TF-IDF → cosine-similarity intent matching) with no server required, so you can open it directly and try it. |

## Running the Python version

```bash
pip install -r requirements.txt
python train_model.py     # trains the model, prints cross-validation accuracy
python chatbot.py         # command-line chat
# or
python app.py             # starts the API on http://localhost:5000/chat
```

Example API call:
```bash
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the fee structure?"}'
```

## Running the live demo

Just open `demo.html` in any browser — it needs no server. It re-implements
the same NLP pipeline (tokenize → TF-IDF → similarity-based intent match)
in JavaScript against the same dataset, and shows a "stamp" under each
answer with the matched intent and confidence score, so you can see the
classifier's reasoning in real time.

## Notes on accuracy & extending the project

This is trained on a small, self-created dataset (5–8 example phrasings
per intent), matching the brief. With so few examples per class, a
25-class softmax classifier naturally produces modest confidence scores —
the `chatbot.py` confidence threshold is tuned accordingly, and the
JS demo uses cosine similarity, which turned out slightly more robust on
this size of dataset. Both include a fallback response for low-confidence
matches rather than guessing.

To improve accuracy for a real deployment, as the brief suggests:
- Add more example phrasings per intent, or merge in a public intent
  classification dataset (e.g. Kaggle's intent classification dataset)
  referenced in the project brief.
- Try word embeddings instead of TF-IDF, or a transformer-based intent
  classifier.
- Log real user queries (with consent) to expand the training set over time.
