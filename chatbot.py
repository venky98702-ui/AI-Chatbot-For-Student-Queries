"""
chatbot.py
Loads the trained intent classifier and the response-mapping dictionary,
and answers a user query. Run directly for a command-line chat session.
"""

import json
import joblib

from preprocess import normalize

MODEL_PATH = "model.joblib"
RESPONSES_PATH = "responses.json"

FALLBACK_RESPONSE = (
    "I'm not fully sure about that one. Could you rephrase, or ask me about "
    "admissions, courses, fees, internships, or placements?"
)

CONFIDENCE_THRESHOLD = 0.12  # below this, we treat the match as unreliable
# Note: with ~25 intents, softmax probabilities are naturally spread thin
# even for a confident/correct top prediction, so this threshold is tuned
# empirically rather than set to a generic 0.5.


class CollegeChatbot:
    def __init__(self, model_path=MODEL_PATH, responses_path=RESPONSES_PATH):
        self.pipeline = joblib.load(model_path)
        with open(responses_path, "r", encoding="utf-8") as f:
            self.responses = json.load(f)

    def get_response(self, user_message: str):
        cleaned = normalize(user_message)
        if not cleaned:
            return FALLBACK_RESPONSE, None, 0.0

        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = self.pipeline.classes_
        best_idx = probs.argmax()
        intent = classes[best_idx]
        confidence = float(probs[best_idx])

        if confidence < CONFIDENCE_THRESHOLD:
            return FALLBACK_RESPONSE, intent, confidence

        return self.responses.get(intent, FALLBACK_RESPONSE), intent, confidence


def main():
    print("College FAQ Chatbot (type 'quit' to exit)\n")
    bot = CollegeChatbot()
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break
        response, intent, confidence = bot.get_response(user_input)
        print(f"Bot [{intent}, {confidence:.2f}]: {response}\n")


if __name__ == "__main__":
    main()
