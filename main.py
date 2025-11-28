from flask import Flask, request, jsonify
from src.chatbot import HealthcareFAQChatbot

app = Flask(__name__)
bot = HealthcareFAQChatbot(faq_csv_path="src/data/faqs.csv")

@app.route("/")
def home():
    return "Healthcare FAQ Chatbot is running. Use /ask endpoint to interact."

@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "Please provide a question in JSON format with key 'question'"}), 400
    
    user_question = data["question"]
    response = bot.ask(user_question)
    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

