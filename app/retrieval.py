"""
Retrieval layer.

Design choice: BM25 (lexical) over the catalog text, not dense embeddings.

Why: assessment names and descriptions are short, technical, and full of
proper nouns (Java, SQL, OPQ32r, Verify G+, ...). BM25 handles exact
terminology matches extremely well and needs no external embedding API call
-- which matters given the assignment's 30s-per-call budget and the fact
that free embedding tiers rate-limit hard. We layer metadata filters
(test_type, duration ceiling, job level) on top so the LLM-extracted
constraints actually narrow the candidate pool instead of just re-ranking
it. See the approach doc for the embedding fallback we evaluated and why we
didn't ship it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.schemas import CatalogItem

TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class ScoredItem:
    item: CatalogItem
    score: float


class CatalogIndex:
    def __init__(self, catalog_path: str | Path):
        self.catalog_path = Path(catalog_path)
        self.items: list[CatalogItem] = []
        self._bm25: BM25Okapi | None = None
        self.load()

    def load(self):
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.items = [CatalogItem(**r) for r in raw]
        corpus = [tokenize(self._doc_text(i)) for i in self.items]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    @staticmethod
    def _doc_text(item: CatalogItem) -> str:
        parts = [
            item.name,
            item.description,
            " ".join(item.test_type_label),
            " ".join(item.job_levels),
        ]
        return " ".join(p for p in parts if p)

    def __len__(self):
        return len(self.items)

    def by_name(self, name: str) -> CatalogItem | None:
        name_l = name.strip().lower()
        for item in self.items:
            if item.name.strip().lower() == name_l:
                return item
        # fuzzy fallback: substring match either direction
        for item in self.items:
            il = item.name.strip().lower()
            if name_l in il or il in name_l:
                return item
        return None

    def search(
        self,
        query: str,
        top_k: int = 10,
        test_types: list[str] | None = None,
        max_duration_minutes: float | None = None,
        job_level_keywords: list[str] | None = None,
        remote_only: bool = False,
    ) -> list[ScoredItem]:
        if not self._bm25 or not query.strip():
            candidates = list(self.items)
            scores = [0.0] * len(candidates)
        else:
            scores_all = self._bm25.get_scores(tokenize(query))
            candidates = list(self.items)
            scores = list(scores_all)

        filtered: list[ScoredItem] = []
        for item, score in zip(candidates, scores):
            if test_types:
                if not set(item.test_type) & set(test_types):
                    continue
            if max_duration_minutes is not None and item.duration_minutes:
                if item.duration_minutes > max_duration_minutes:
                    continue
            if job_level_keywords:
                levels = " ".join(item.job_levels).lower()
                if not any(k.lower() in levels for k in job_level_keywords):
                    # don't hard-exclude on level (many items have no level data) —
                    # instead lightly penalize by skipping only when levels ARE known
                    if item.job_levels:
                        continue
            if remote_only and item.remote_testing is False:
                continue
            filtered.append(ScoredItem(item=item, score=float(score)))

        filtered.sort(key=lambda si: si.score, reverse=True)
        return filtered[:top_k]
