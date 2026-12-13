"""Configurable embeddings with a model-isolated persistent cache."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import Callable

import numpy as np

from config import SCHEMA_VERSION, Settings, digest
from llm_provider import Providers

BGE_QUERY = "Represent this sentence for searching relevant passages: "


def normalized(vectors: list[list[float]], expected: int | None = None) -> list[list[float]]:
    matrix = np.asarray(vectors, dtype=np.float32)
    if (matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all()
            or (expected is not None and matrix.shape[1] != expected)):
        raise ValueError("Incompatible or invalid embedding dimensions")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Embedding contains an invalid norm")
    return (matrix / norms).tolist()


class Embedder:
    def __init__(self, settings: Settings, providers: Providers | None = None, *,
                 encoder: Callable[[list[str], bool], list[list[float]]] | None = None):
        self.settings = settings
        self.providers = providers or Providers(settings)
        self.provider = settings.embedding_provider
        self.model = settings.model(self.provider, "embedding")
        self.revision = settings.embedding_revision
        self.identity = digest([SCHEMA_VERSION, self.provider, self.model, self.revision, "mean-windows-v1"])
        self.encoder = encoder
        self.local = None
        self.dimension: int | None = None
        settings.storage.mkdir(parents=True, exist_ok=True)
        self.cache = settings.storage / "embeddings.sqlite3"

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        keys = [digest([self.identity, query, text]) for text in texts]
        vectors = {}
        with closing(sqlite3.connect(self.cache, timeout=30)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vector TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS dimensions (id TEXT PRIMARY KEY, size INTEGER NOT NULL)")
            row = conn.execute("SELECT size FROM dimensions WHERE id=?", (self.identity,)).fetchone()
            self.dimension = row[0] if row else None
            batches = dict(zip(keys, texts))
            ids = list(batches)
            size = self.settings.embedding_batch_size
            for i in range(0, len(ids), size):
                batch = ids[i:i + size]
                marks = ",".join("?" for _ in batch)
                for key, raw in conn.execute(f"SELECT id, vector FROM embeddings WHERE id IN ({marks})", batch):
                    try:
                        vectors[key] = normalized([json.loads(raw)], self.dimension)[0]
                    except (ValueError, TypeError):
                        conn.execute("DELETE FROM embeddings WHERE id=?", (key,))
                remaining = [key for key in batch if key not in vectors]
                if not remaining:
                    continue
                raw = self._encode([batches[key] for key in remaining], query)
                if len(raw) != len(remaining):
                    raise ValueError("Embedding provider returned an unexpected vector count")
                generated = normalized(raw, self.dimension)
                self.dimension = len(generated[0])
                conn.execute("INSERT OR IGNORE INTO dimensions VALUES (?, ?)", (self.identity, self.dimension))
                if conn.execute("SELECT size FROM dimensions WHERE id=?", (self.identity,)).fetchone()[0] != self.dimension:
                    raise ValueError("Embedding dimension changed for this model. Choose a different model revision.")
                vectors.update(zip(remaining, generated))
                conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                                 [(key, json.dumps(vectors[key])) for key in remaining])
                conn.commit()
        return [vectors[key] for key in keys]

    def _encode(self, texts: list[str], query: bool) -> list[list[float]]:
        if self.encoder:
            return self.encoder(texts, query)
        if self.provider != "local":
            return self.providers.embed(self.provider, self.model, texts, query=query)
        if self.local is None:
            from sentence_transformers import SentenceTransformer

            self.local = SentenceTransformer(self.model, revision=self.revision, device="cpu", trust_remote_code=False)
        kwargs = {"normalize_embeddings": True, "batch_size": self.settings.embedding_batch_size,
                  "show_progress_bar": False}
        if query:
            prompt = BGE_QUERY if self.model.lower().startswith("baai/bge-") else None
            return self.local.encode_query(texts, prompt=prompt, **kwargs).tolist()

        tokenizer = self.local.tokenizer
        limit = self.local.max_seq_length - tokenizer.num_special_tokens_to_add()
        windows = []
        cuts = [0]
        for text in texts:
            tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            if len(tokens) <= limit:
                windows.append(text)
            else:
                stride = max(1, limit - 32)
                for start in range(0, len(tokens), stride):
                    windows.append(tokenizer.decode(tokens[start:start + limit], skip_special_tokens=True))
                    if start + limit >= len(tokens):
                        break
            cuts.append(len(windows))
        vectors = self.local.encode_document(windows, **kwargs)
        return [vectors[start:end].mean(axis=0).tolist() for start, end in zip(cuts, cuts[1:])]
