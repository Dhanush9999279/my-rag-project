# src/retriever.py
# WHAT THIS DOES: Searches the vector database to find chunks most relevant
# to the user's question. This is the HEART of RAG.
#
# HOW IT WORKS:
# 1. Convert the question into a vector
# 2. Compare with EVERY chunk's vector using cosine similarity math
# 3. Return the top N most similar chunks

import numpy as np
from typing import List, Tuple
from src.embedder import embed_single_text, get_database


def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
    """
    Measures how similar two vectors are. Score between -1.0 and 1.0.
    
    1.0  = identical meaning
    0.5  = somewhat related  
    0.0  = completely unrelated
    
    FORMULA: similarity = (A · B) / (||A|| × ||B||)
    
    We built this ourselves with numpy — NOT using any library.
    This is what makes your project impressive vs just using FAISS.
    """
    a = np.array(vector_a)
    b = np.array(vector_b)

    dot_product = np.dot(a, b)
    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return float(dot_product / (magnitude_a * magnitude_b))


def retrieve_top_chunks(question: str, top_n: int = 3) -> List[Tuple[str, float]]:
    """
    Finds the most relevant chunks for a given question.
    
    Returns: List of (chunk_text, similarity_score) sorted best-first
    """
    vector_db = get_database()

    if not vector_db:
        print("[Retriever] ⚠️  Database is empty! Load a document first.")
        return []

    # Convert question to vector
    print(f"[Retriever] Searching for: '{question}'")
    question_vector = embed_single_text(question)

    # Compare with every chunk
    similarities = []
    for chunk_text, chunk_vector in vector_db:
        score = cosine_similarity(question_vector, chunk_vector)
        similarities.append((chunk_text, score))

    # Sort highest score first
    similarities.sort(key=lambda x: x[1], reverse=True)

    top_results = similarities[:top_n]

    print(f"[Retriever] ✅ Top {top_n} results:")
    for i, (chunk, score) in enumerate(top_results):
        print(f"  [{i+1}] Score: {score:.4f} | {chunk[:70].strip()}...")

    return top_results


def format_context(retrieved_chunks: List[Tuple[str, float]]) -> str:
    """
    Combines retrieved chunks into one context string for the LLM.
    """
    parts = []
    for i, (chunk, score) in enumerate(retrieved_chunks):
        parts.append(f"[Source {i+1} | Relevance Score: {score:.3f}]\n{chunk}")
    return "\n\n---\n\n".join(parts)