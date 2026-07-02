from __future__ import annotations


def recall_at_k(recommended_names: list[str], relevant_names: list[str], k: int = 10) -> float:
    if not relevant_names:
        return 1.0  # nothing to find -> vacuously satisfied
    top_k = set(n.strip().lower() for n in recommended_names[:k])
    relevant = set(n.strip().lower() for n in relevant_names)
    hit = len(top_k & relevant)
    return hit / len(relevant)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def urls_are_grounded(recommendation_urls: list[str], catalog_urls: set[str]) -> bool:
    return all(u in catalog_urls for u in recommendation_urls)
