# main.py
# WHAT THIS DOES: The command line version of your RAG system.
# HOW TO RUN: python main.py
# It will load the knowledge base and let you chat with it in terminal.

import os
import sys
from src.loader import load_pdf_as_chunks, load_text_as_chunks
from src.embedder import build_vector_database, save_database, load_database
from src.generator import run_rag_pipeline
from src.evaluator import run_full_evaluation

SAMPLE_TEXT = """
Retrieval-Augmented Generation (RAG) is an AI technique that combines information retrieval
with text generation. Instead of relying solely on a language model's training data,
RAG retrieves relevant documents from a knowledge base and uses them as context for generation.

RAG was introduced by researchers at Facebook AI Research (FAIR) in 2020.
The original paper is titled Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.

The RAG pipeline has three main steps:
1. Indexing: Documents are split into chunks and converted into vector embeddings.
2. Retrieval: Given a query, the most similar chunks are retrieved using cosine similarity.
3. Generation: The retrieved chunks are passed as context to an LLM to generate the final answer.

Embeddings are dense vector representations of text. Similar texts have similar vectors.
The cosine similarity formula measures the angle between two vectors.
A score of 1.0 means identical meaning. A score of 0.0 means completely unrelated.

FAISS is a library for efficient similarity search built by Facebook AI.
In this project, cosine similarity is implemented from scratch using NumPy instead of FAISS.
This means we understand every single line of math happening inside our system.

LangChain is a popular framework for building RAG applications with many abstractions.
Ollama is a free tool that runs large language models locally on your laptop.
The nomic-embed-text model creates text embeddings locally.
The llama3.2 model generates natural language answers locally.

IIT Madras is one of the premier engineering institutions in India located in Chennai.
It offers a BS in Data Science and Applications program launched in 2020.
The program covers mathematics, statistics, machine learning, and Python programming.
Students from all over India can join through an online qualifier process.
"""


def setup(pdf_path: str = None):
    """
    Loads the document and builds the vector database.
    If a saved database exists, loads that instead (saves time).
    """
    print("\n" + "="*60)
    print("         MY RAG SYSTEM — STARTING UP")
    print("="*60)

    # Try loading saved database first
    if load_database():
        print("[Setup] ✅ Using saved database. Ready instantly!")
        return

    # Load document
    if pdf_path and os.path.exists(pdf_path):
        print(f"[Setup] Loading PDF: {pdf_path}")
        chunks = load_pdf_as_chunks(pdf_path, chunk_size=500, chunk_overlap=100)
    else:
        print("[Setup] No PDF provided. Using built-in sample knowledge.")
        chunks = load_text_as_chunks(SAMPLE_TEXT, chunk_size=500, chunk_overlap=100)

    # Build vector database
    build_vector_database(chunks)

    # Save for next time so we don't rebuild
    save_database()
    print("[Setup] ✅ Setup complete!")


def chat_loop():
    """
    Interactive question-answer loop in the terminal.
    Type your question, get an answer. Simple as that.
    """
    print("\n" + "="*60)
    print("         ASK ME ANYTHING ABOUT YOUR DOCUMENT!")
    print("  Commands:")
    print("  - Type any question and press Enter")
    print("  - Type 'eval'    → run evaluation report")
    print("  - Type 'sources' → show retrieved chunks from last question")
    print("  - Type 'quit'    → exit")
    print("="*60 + "\n")

    last_result = None

    while True:
        try:
            question = input("You: ").strip()
        except KeyboardInterrupt:
            print("\n\nExiting. Goodbye!")
            break

        if not question:
            continue

        if question.lower() in ['quit', 'exit', 'bye', 'q']:
            print("\nGoodbye! Great work building your RAG system! 🚀")
            break

        if question.lower() == 'eval':
            run_full_evaluation()
            continue

        if question.lower() == 'sources':
            if last_result and last_result['sources']:
                print("\n--- RETRIEVED SOURCES ---")
                for i, (preview, score) in enumerate(last_result['sources']):
                    print(f"\nSource {i+1} (similarity: {score}):")
                    print(f"  {preview}")
                print("-------------------------\n")
            else:
                print("No previous question found. Ask something first!\n")
            continue

        # Run the full RAG pipeline
        print()
        last_result = run_rag_pipeline(question, top_n=3)
        print(f"\nAI: {last_result['answer']}\n")
        print("-" * 60)


def main():
    # If user passes a PDF path: python main.py myfile.pdf
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/knowledge.pdf"
    setup(pdf_path)
    chat_loop()


if __name__ == "__main__":
    main()