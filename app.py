"""
app.py
Step: API Integration.
A minimal Flask API exposing the chatbot to a web or mobile front end.

Run:
    python app.py
Then POST to:
    http://localhost:5000/chat   {"message": "What is the fee structure?"}
"""

from flask import Flask, request, jsonify
from flask_cors import CORS

from chatbot import CollegeChatbot

app = Flask(__name__)
CORS(app)

bot = CollegeChatbot()


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")
    if not message.strip():
        return jsonify({"error": "message is required"}), 400

    response, intent, confidence = bot.get_response(message)
    return jsonify({
        "response": response,
        "intent": intent,
        "confidence": round(confidence, 3),
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
