"""Dense, BM25, reciprocal rank fusion, and cross-encoder retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal

from rank_bm25 import BM25Okapi

from config import Settings
from embeddings import Embedder
from pdf_processor import Element, reporting_periods
from vector_store import BASELINE, MULTIMODAL, Filters, VectorStore

Mode = Literal["baseline", "multimodal", "fusion", "hybrid"]
FINANCIAL_TOKEN = re.compile(r"(?<!\w)\(?[-−+]?\$?\d[\d,]*(?:\.\d+)?%?\)?|[a-z][a-z0-9]*", re.I)


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("−", "-")
    tokens = [token.replace(",", "") for token in FINANCIAL_TOKEN.findall(normalized)]
    return tokens + [period.lower() for period in reporting_periods(text)]


@dataclass
class Hit:
    element: Element
    dense: float | None = None
    bm25: float | None = None
    fusion: float | None = None
    rerank: float | None = None


def reciprocal_rank_fusion(*rankings: list[str], constant: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0.0) + 1 / (constant + position)
    return dict(sorted(scores.items(), key=lambda entry: (-entry[1], entry[0])))


class SparseIndex:
    def __init__(self, elements: list[Element]):
        self.rows = elements
        self.tokens = [tokenize(f"{row.source_document} {row.section} {row.text}") for row in elements]
        self.vocabulary = [set(tokens) for tokens in self.tokens]
        self.bm25 = BM25Okapi(self.tokens) if any(self.tokens) else None

    def search(self, question: str, filters: Filters, limit: int) -> list[tuple[str, float]]:
        if self.bm25 is None:
            return []
        terms = tokenize(question)
        unique = set(terms)
        scores = self.bm25.get_scores(terms)
        matches = [(row.id, float(score)) for row, score, vocab in zip(self.rows, scores, self.vocabulary)
                   if not unique.isdisjoint(vocab) and filters.matches(row)]
        return sorted(matches, key=lambda item: (-item[1], item[0]))[:limit]


class Reranker:
    def __init__(self, settings: Settings, predict: Callable | None = None):
        self.settings = settings
        self.predict = predict

    def rank(self, question: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        if self.predict is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.settings.reranker_model, revision=self.settings.cross_encoder_revision,
                                 device="cpu", trust_remote_code=False)
            self.predict = model.predict
        pairs = [(question, f"{hit.element.section} | {hit.element.source_document}\n{hit.element.text}") for hit in hits]
        scores = self.predict(pairs)
        if len(scores) != len(hits):
            raise ValueError("Reranker returned an unexpected score count")
        for hit, score in zip(hits, scores):
            hit.rerank = float(score)
        return sorted(hits, key=lambda hit: (-hit.rerank, -(hit.fusion or 0), hit.element.id))


class Retriever:
    def __init__(self, settings: Settings, elements: list[Element], store: VectorStore, embedder: Embedder,
                 reranker: Reranker | None = None):
        self.settings, self.store, self.embedder = settings, store, embedder
        self.elements = {row.id: row for row in elements}
        self.sparse: SparseIndex | None = None
        self.reranker = reranker or Reranker(settings)

    def search(self, question: str, *, mode: Mode = "hybrid", filters: Filters = Filters(),
               top_k: int | None = None) -> list[Hit]:
        k = self.settings.top_k if top_k is None else top_k
        budget = self.settings.retrieval_candidates
        if not 1 <= k <= budget:
            raise ValueError("Top-k must be between 1 and RETRIEVAL_CANDIDATES")
        if not question.strip():
            raise ValueError("Question must not be empty")
        if mode == "baseline" and filters.category == "graph":
            return []
        vector = self.embedder.encode([question], query=True)[0]
        collection = BASELINE if mode == "baseline" else MULTIMODAL
        dense = dict(self.store.search(collection, vector, filters, budget))
        if mode in {"baseline", "multimodal"}:
            return [Hit(self.elements[key], dense=score) for key, score in list(dense.items())[:k]]
        if self.sparse is None:
            self.sparse = SparseIndex(list(self.elements.values()))
        sparse = dict(self.sparse.search(question, filters, budget))
        fusion = reciprocal_rank_fusion(list(dense), list(sparse))
        hits = [Hit(self.elements[key], dense.get(key), sparse.get(key), score)
                for key, score in list(fusion.items())[:budget]]
        if mode == "hybrid":
            hits = self.reranker.rank(question, hits)
        return hits[:k]
