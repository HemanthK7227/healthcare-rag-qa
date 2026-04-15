"""
Evaluate retrieval quality using MRR and Hit@K metrics.

Usage:
    python scripts/evaluate_retrieval.py --test-file docs/test_queries.json
"""
import json, sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.services.vector_store import VectorStore

def reciprocal_rank(retrieved_docs: list, relevant_doc: str) -> float:
    for i, doc in enumerate(retrieved_docs):
        if relevant_doc in doc.get("metadata", {}).get("document", ""):
            return 1.0 / (i + 1)
    return 0.0

def hit_at_k(retrieved_docs: list, relevant_doc: str, k: int) -> int:
    return int(any(
        relevant_doc in d.get("metadata", {}).get("document", "")
        for d in retrieved_docs[:k]
    ))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True)
    args = parser.parse_args()

    with open(args.test_file) as f:
        test_cases = json.load(f)

    store = VectorStore()
    mrr, hit3, hit5 = [], [], []

    for tc in test_cases:
        results = store.similarity_search(tc["query"], top_k=5)
        mrr.append(reciprocal_rank(results, tc["relevant_document"]))
        hit3.append(hit_at_k(results, tc["relevant_document"], k=3))
        hit5.append(hit_at_k(results, tc["relevant_document"], k=5))

    print(f"MRR:    {sum(mrr)/len(mrr):.3f}")
    print(f"Hit@3:  {sum(hit3)/len(hit3):.3f}")
    print(f"Hit@5:  {sum(hit5)/len(hit5):.3f}")

if __name__ == "__main__":
    main()
