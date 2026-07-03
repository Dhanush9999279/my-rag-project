# src/evaluator.py
# WHAT THIS DOES: Tests how good your RAG system is.
# Asks test questions and scores the answers automatically.
# This is what separates a school project from a professional project.

from src.generator import run_rag_pipeline
from typing import List, Dict

TEST_QUESTIONS = [
    "What is the main topic of this document?",
    "What are the key points discussed?",
    "What conclusions are drawn?",
    "What recommendations are made?",
    "Who are the main subjects or entities mentioned?",
]


def evaluate_retrieval_quality(retrieved_chunks: List, question: str) -> Dict:
    """
    Scores retrieval quality based on:
    1. Number of chunks retrieved (coverage)
    2. Average similarity score (relevance)
    3. Top similarity score (best match quality)
    """
    if not retrieved_chunks:
        return {"coverage": 0, "avg_score": 0.0, "top_score": 0.0, "grade": "F"}

    scores = [score for _, score in retrieved_chunks]
    avg_score = sum(scores) / len(scores)
    top_score = max(scores)

    if top_score >= 0.85:
        grade = "A"
    elif top_score >= 0.75:
        grade = "B"
    elif top_score >= 0.65:
        grade = "C"
    elif top_score >= 0.50:
        grade = "D"
    else:
        grade = "F"

    return {
        "coverage": len(retrieved_chunks),
        "avg_score": round(avg_score, 4),
        "top_score": round(top_score, 4),
        "grade": grade
    }


def run_full_evaluation(custom_questions: List[str] = None) -> Dict:
    """
    Runs the RAG pipeline on multiple test questions and reports results.
    """
    from src.retriever import retrieve_top_chunks

    questions = custom_questions if custom_questions else TEST_QUESTIONS

    print("\n" + "="*60)
    print("        RAG SYSTEM EVALUATION REPORT")
    print("="*60)

    all_results = []
    grades = []

    for i, question in enumerate(questions):
        print(f"\n[{i+1}/{len(questions)}] Q: {question}")

        result = run_rag_pipeline(question, top_n=3)
        retrieved = retrieve_top_chunks(question, top_n=3)
        quality = evaluate_retrieval_quality(retrieved, question)

        print(f"  Grade: {quality['grade']} | Top Score: {quality['top_score']} | Avg Score: {quality['avg_score']}")
        print(f"  Answer: {result['answer'][:120]}...")

        all_results.append({
            "question": question,
            "answer": result['answer'],
            "quality": quality
        })
        grades.append(quality['grade'])

    # Overall summary
    grade_map = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}
    avg_gpa = sum(grade_map[g] for g in grades) / len(grades)

    if avg_gpa >= 3.5:
        overall = "EXCELLENT"
    elif avg_gpa >= 2.5:
        overall = "GOOD"
    elif avg_gpa >= 1.5:
        overall = "NEEDS IMPROVEMENT"
    else:
        overall = "POOR"

    print("\n" + "="*60)
    print(f"  OVERALL PERFORMANCE: {overall}")
    print(f"  Questions tested: {len(questions)}")
    print(f"  Grade distribution: { {g: grades.count(g) for g in set(grades)} }")
    print("="*60 + "\n")

    return {
        "results": all_results,
        "overall": overall,
        "grades": grades
    }