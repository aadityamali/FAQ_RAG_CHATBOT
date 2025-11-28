import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util

# Load the CSV
faq_df = pd.read_csv("data/faqs.csv")  # <- points to your CSV

# Load the model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Precompute embeddings for all questions
faq_embeddings = model.encode(faq_df['question'].tolist(), convert_to_tensor=True)

app = FastAPI()

class Question(BaseModel):
    question: str

@app.post("/ask")
def ask_question(q: Question):
    # Encode the user's question
    question_embedding = model.encode(q.question, convert_to_tensor=True)

    # Compute cosine similarity
    scores = util.cos_sim(question_embedding, faq_embeddings)[0]

    # Find the index of the most similar FAQ
    best_idx = scores.argmax().item()
    answer = faq_df.iloc[best_idx]['answer']
    return {"answer": answer}
