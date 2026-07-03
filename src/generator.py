# src/generator.py
# WHAT THIS DOES: Takes the retrieved chunks + user question
# and asks llama3.2 to generate a final answer.
# This is the "G" in RAG — Generation.

import ollama
from typing import List, Tuple

LANGUAGE_MODEL = "llama3.2"


def generate_answer(question: str, context: str) -> str:
    """
    Sends question + context to llama3.2 and returns the answer.
    
    KEY POINT: We tell the LLM to ONLY use the provided context.
    This prevents hallucination — the LLM can't make things up!
    This is what makes RAG more trustworthy than plain ChatGPT.
    """
    print(f"\n[Generator] Asking {LANGUAGE_MODEL}...")

    system_prompt = """You are a precise and helpful assistant.
Answer the user's question based STRICTLY on the context provided below.

RULES:
1. Only use information from the provided context. Do NOT use outside knowledge.
2. If the answer is not in the context, say: "I don't have enough information in my knowledge base to answer this."
3. Be concise but complete.
4. Mention Source numbers when referencing specific information.

CONTEXT:
{context}"""

    response = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt.format(context=context)
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    answer = response['message']['content']
    print(f"[Generator] ✅ Answer ready.")
    return answer


def run_rag_pipeline(question: str, top_n: int = 3) -> dict:
    """
    Runs the COMPLETE RAG pipeline:
    Question → Retrieve → Augment → Generate → Answer
    
    Returns a dict with question, context, answer, and sources.
    """
    from src.retriever import retrieve_top_chunks, format_context

    # RETRIEVE: Find relevant chunks
    retrieved = retrieve_top_chunks(question, top_n=top_n)

    if not retrieved:
        return {
            "question": question,
            "context": "",
            "answer": "No relevant information found in the knowledge base.",
            "sources": []
        }

    # AUGMENT: Format into context string
    context = format_context(retrieved)

    # GENERATE: Ask LLM for answer
    answer = generate_answer(question, context)

    return {
        "question": question,
        "context": context,
        "answer": answer,
        "sources": [(chunk[:120] + "...", round(score, 4)) for chunk, score in retrieved]
    }