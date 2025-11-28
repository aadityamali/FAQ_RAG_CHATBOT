from src.retriever import FAQRetriever

def main():
    retriever = FAQRetriever('src/data/faqs.csv')

    # Example queries
    queries = [
        "What are the symptoms of COVID-19?",
        "How can I prevent diabetes?",
        "Tell me about flu."
    ]

    for query in queries:
        result = retriever.retrieve_answer(query)
        print(f"Query: {result['query']}")
        print(f"Best Match: {result['best_question']} (Similarity: {result['similarity']})")
        print(f"Answer: {result['answer']}")
        print("=" * 50)

if __name__ == "__main__":
    main()
