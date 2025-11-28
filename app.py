from flask import Flask, request, jsonify
import numpy as np
from src.retriever import FAQRetriever

app = Flask(__name__)

# Initialize retriever
retriever = FAQRetriever("src/data/faqs.csv")

# Helper function: recursively convert NumPy types to native Python types
def convert_to_serializable(obj):
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(i) for i in obj]
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj

@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json()
    question = data.get("question", "").strip()
    
    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Retrieve answer
    result = retriever.retrieve_answer(question)

    # Convert all NumPy types to native Python types
    result = convert_to_serializable(result)
    
    return jsonify(result)

@app.route("/")
def home():
    return "✅ Healthcare FAQ Chatbot API is running!"

if __name__ == "__main__":
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # suppress tokenizer fork warning
    app.run(debug=True, port=5000)
