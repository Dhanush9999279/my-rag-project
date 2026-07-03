# src/embedder.py
# WHAT THIS DOES: Converts each text chunk into a list of numbers called a "vector"
# Why? Computers can't compare words — but they CAN compare numbers!
# Similar sentences → similar numbers. This is the magic of embeddings.

import ollama
import numpy as np
import pickle
import os
from typing import List, Tuple

EMBEDDING_MODEL = "nomic-embed-text"

# Our database — stores (text, vector) pairs
# Example: ("The sky is blue", [0.12, -0.45, 0.78, ...768 numbers...])
VECTOR_DB: List[Tuple[str, List[float]]] = []


def embed_single_text(text: str) -> List[float]:
    """Converts ONE piece of text into a vector of ~768 numbers."""
    response = ollama.embed(model=EMBEDDING_MODEL, input=text)
    return response['embeddings'][0]


def build_vector_database(chunks: List[str]) -> List[Tuple[str, List[float]]]:
    """
    Takes ALL chunks and converts each one into an embedding.
    Stores everything in VECTOR_DB.
    This is the "indexing" step — done ONCE when you load a document.
    """
    global VECTOR_DB
    VECTOR_DB = []

    print(f"\n[Embedder] Converting {len(chunks)} chunks into vectors...")
    print(f"[Embedder] Using model: {EMBEDDING_MODEL}")
    print(f"[Embedder] Running locally — no internet needed!\n")

    for i, chunk in enumerate(chunks):
        vector = embed_single_text(chunk)
        VECTOR_DB.append((chunk, vector))
        if (i + 1) % 5 == 0 or i == len(chunks) - 1:
            print(f"[Embedder] Progress: {i+1}/{len(chunks)} chunks indexed...")

    print(f"\n[Embedder] ✅ Done! {len(VECTOR_DB)} entries in database.")
    return VECTOR_DB


def save_database(filepath: str = "data/vector_db.pkl"):
    """Saves the vector database to disk so you don't rebuild every time."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(VECTOR_DB, f)
    print(f"[Embedder] 💾 Database saved to '{filepath}'")


def load_database(filepath: str = "data/vector_db.pkl") -> bool:
    """Loads a previously saved database. Returns True if found, False if not."""
    global VECTOR_DB
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            VECTOR_DB = pickle.load(f)
        print(f"[Embedder] ✅ Loaded database: {len(VECTOR_DB)} entries from '{filepath}'")
        return True
    print(f"[Embedder] No saved database at '{filepath}'. Will build fresh.")
    return False


def get_database() -> List[Tuple[str, List[float]]]:
    """Returns the current in-memory vector database."""
    return VECTOR_DB