import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class FAQRetriever:
    def __init__(self, faq_csv_path="src/data/faqs.csv"):
        self.faq_df = pd.read_csv(faq_csv_path)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Drop empty or invalid rows
        self.faq_df = self.faq_df.dropna(subset=['question', 'answer'])
        self.faq_df['question'] = self.faq_df['question'].astype(str)

        # Create embeddings for all questions
        self.faq_df['embedding'] = self.faq_df['question'].apply(lambda x: self.model.encode(x))

    def retrieve_answer(self, user_query):
        user_embedding = self.model.encode(user_query)
        self.faq_df['similarity'] = self.faq_df['embedding'].apply(
            lambda x: cosine_similarity([user_embedding], [x])[0][0]
        )

        best_match = self.faq_df.sort_values('similarity', ascending=False).iloc[0]
        return {
            "query": user_query,
            "best_question": best_match['question'],
            "answer": best_match['answer'],
            "similarity": round(best_match['similarity'], 2)
        }

if __name__ == "__main__":
    retriever = FAQRetriever()
    result = retriever.retrieve_answer("How can I prevent diabetes?")
    print(result)
