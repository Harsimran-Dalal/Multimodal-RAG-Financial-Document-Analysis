"""Incremental persistent cosine collections backed by ChromaDB."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from filelock import FileLock

from config import Settings, digest, now, read_json, save_json
from embeddings import Embedder
from llm_provider import Providers
from pdf_processor import Element, load_processed

LOG = logging.getLogger(__name__)
BASELINE = "tesla_text_tables"
MULTIMODAL = "tesla_multimodal"


@dataclass(frozen=True)
class Filters:
    """Report filters are separate from periods mentioned in financial evidence."""

    year: int | None = None
    quarter: str | None = None
    category: str | None = None

    def matches(self, row: Element) -> bool:
        return all(value is None or getattr(row, field) == value
                   for field, value in vars(self).items())

    def where(self) -> dict | None:
        terms = [{key: value} for key, value in vars(self).items() if value is not None]
        return {"$and": terms} if len(terms) > 1 else terms[0] if terms else None


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.settings = settings
        self.embedder = embedder
        settings.storage.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.storage / "chromadb"),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        self.state = settings.storage / "index_manifest.json"
        self.lock = FileLock(str(settings.storage / "index.lock"), timeout=30)
        self.pending = settings.storage / "index_pending"
        self.dataset_hash: str | None = None

    def build(self, elements: list[Element], dataset_hash: str, *, force: bool = False) -> dict:
        if not elements:
            raise ValueError("Cannot index an empty corpus")
        records = {row.id: row for row in elements}
        if len(records) != len(elements):
            raise ValueError("Duplicate chunk IDs in processed corpus")
        fingerprint = {row.id: digest(row.model_dump(mode="json")) for row in elements}
        size = self.settings.embedding_batch_size
        counts = {}
        with self.lock:
            self.pending.touch()
            names = {item if isinstance(item, str) else item.name for item in self.client.list_collections()}
            for name in (BASELINE, MULTIMODAL):
                collection = self.client.get_collection(name, embedding_function=None) if name in names else None
                if collection is not None and (force or (collection.metadata or {}).get("embedding") != self.embedder.identity):
                    self.client.delete_collection(name)
                    collection = None
                if collection is None:
                    collection = self.client.create_collection(
                        name, metadata={"embedding": self.embedder.identity, "hnsw:space": "cosine"},
                        embedding_function=None)
                wanted = {key for key, row in records.items() if name == MULTIMODAL or row.category != "graph"}
                old = collection.get(include=["metadatas"])
                existing = {key: data.get("record_fingerprint") for key, data in zip(old["ids"], old["metadatas"])}
                stale = sorted(existing.keys() - wanted)
                changed = sorted(key for key in wanted if existing.get(key) != fingerprint[key])
                LOG.info("%s: %d upserts, %d removals, %d unchanged", name, len(changed), len(stale),
                         len(wanted) - len(changed))
                for index in range(0, len(changed), size):
                    keys = changed[index:index + size]
                    rows = [records[key] for key in keys]
                    preamble = [f"{row.section}\n{row.text}" for row in rows]
                    vectors = self.embedder.encode(preamble)
                    collection.upsert(ids=keys, embeddings=vectors, documents=[row.text for row in rows],
                                      metadatas=[self._metadata(row, fingerprint[row.id]) for row in rows])
                for index in range(0, len(stale), size):
                    collection.delete(ids=stale[index:index + size])
                counts[name] = collection.count()
            dimension = self.embedder.dimension
            if dimension is None and self.state.exists():
                old_state = read_json(self.state)
                if old_state.get("embedding_id") == self.embedder.identity:
                    dimension = old_state.get("embedding_dimension")
            if dimension is None:
                row = self.client.get_collection(MULTIMODAL, embedding_function=None).get(
                    limit=1, include=["embeddings"])
                dimension = len(row["embeddings"][0])
            manifest = {"dataset_hash": dataset_hash, "embedding_id": self.embedder.identity,
                        "embedding_model": self.embedder.model, "embedding_provider": self.embedder.provider,
                        "embedding_revision": self.embedder.revision, "embedding_dimension": dimension,
                        "collections": counts, "created_at": now()}
            save_json(self.state, manifest)
            self.pending.unlink(missing_ok=True)
        return manifest

    @staticmethod
    def _metadata(row: Element, fingerprint: str) -> dict:
        values = row.model_dump(exclude={"text", "table_rows", "reporting_periods"}, exclude_none=True)
        values["reporting_periods"] = ",".join(row.reporting_periods)
        values["record_fingerprint"] = fingerprint
        return values

    def verify(self, dataset_hash: str) -> dict:
        if self.pending.exists():
            raise ValueError("Index update is incomplete. Run index again.")
        if not self.state.is_file():
            raise ValueError("No vector index. Run index first.")
        manifest = read_json(self.state)
        if manifest["embedding_id"] != self.embedder.identity:
            raise ValueError("Embedding configuration changed. Run index to rebuild the collections.")
        if manifest["dataset_hash"] != dataset_hash:
            raise ValueError("Vector index is stale. Run index after preprocess.")
        self.dataset_hash = dataset_hash
        return manifest

    def search(self, name: str, vector: list[float], filters: Filters, limit: int) -> list[tuple[str, float]]:
        with self.lock:
            if self.dataset_hash is not None:
                self.verify(self.dataset_hash)
            collection = self.client.get_collection(name, embedding_function=None)
            count = collection.count()
            if not count:
                return []
            result = collection.query(query_embeddings=[vector], where=filters.where(), n_results=min(limit, count),
                                      include=["distances"])
        return [(key, 1 - float(distance)) for key, distance in zip(result["ids"][0], result["distances"][0])]


def build_index(settings: Settings, *, force: bool = False,
                providers: Providers | None = None) -> dict:
    rows, manifest = load_processed(settings)
    return VectorStore(settings, Embedder(settings, providers)).build(rows, manifest["elements_sha256"], force=force)
