from src.retriever import FAQRetriever

class Chatbot:
    def __init__(self, faq_csv="src/data/faqs.csv"):
        self.retriever = FAQRetriever(faq_csv)

    def ask(self, user_query):
        # Retrieve answer from FAQRetriever (without top_k)
        result = self.retriever.retrieve_answer(user_query)
        return result

def main():
    bot = Chatbot()
    print("Healthcare FAQ Chatbot (type 'exit' to quit)")
    while True:
        query = input("Ask a healthcare question (or 'exit' to quit): ")
        if query.lower() == "exit":
            print("Goodbye!")
            break
        response = bot.ask(query)
        print(f"\nQuery: {response['query']}")
        print(f"Best Match: {response['best_question']} (Similarity: {response['similarity']})")
        print(f"Answer: {response['answer']}\n")
        print("="*50)

if __name__ == "__main__":
    main()

