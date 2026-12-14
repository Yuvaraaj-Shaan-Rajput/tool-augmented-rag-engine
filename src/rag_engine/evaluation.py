"""Retrieval metrics over explicit chunk-level relevance judgments."""
from statistics import mean


def metrics_at_k(retrieved, relevant, k):
    if type(k) is not int or k < 1 or not relevant:
        raise ValueError("Positive k and nonempty relevant IDs required")
    ids = [item["id"] for item in retrieved[:k]]
    hits = set(ids) & set(relevant)
    return {"precision": len(hits)/k, "recall": len(hits)/len(set(relevant)),
            "reciprocal_rank": next((1/rank for rank, cid in enumerate(ids, 1) if cid in relevant), 0.0)}


def evaluate(index, judgments, k=3):
    if not judgments:
        raise ValueError("No judgments supplied")
    rows = [{"query": j["query"], **metrics_at_k(index.search(j["query"], k), set(j["relevant"]), k)} for j in judgments]
    return {"k": k, "queries": len(rows), "mean_precision": mean(r["precision"] for r in rows),
            "mean_recall": mean(r["recall"] for r in rows), "mrr": mean(r["reciprocal_rank"] for r in rows), "details": rows}
