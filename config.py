"""Configuration and deterministic, atomic serialization shared by CLI commands."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = 2
Quarter = Literal["Q1", "Q2", "Q3", "Q4"]
Cloud = Literal["gemini", "openrouter"]
Category = Literal["text", "table", "graph"]


class Settings(BaseModel):
    """Validated settings loaded only from project .env and process environment."""
    model_config = ConfigDict(hide_input_in_errors=True)

    root: Path = ROOT
    openrouter_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    vision_provider: Cloud = "gemini"
    generation_provider: Cloud = "openrouter"
    vision_fallback: Cloud | None = None
    generation_fallback: Cloud | None = None
    embedding_provider: Literal["local", "gemini", "openrouter"] = "local"
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    gemini_text_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-2"
    openrouter_text_model: str = "google/gemini-3.5-flash-lite"
    openrouter_vision_model: str = "google/gemini-3.5-flash-lite"
    openrouter_embedding_model: str = "openai/text-embedding-3-small"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    local_embedding_revision: str | None = None
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_revision: str | None = None
    top_k: int = Field(10, ge=1, le=50)
    retrieval_candidates: int = Field(30, ge=10, le=200)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_retries: int = Field(3, ge=0, le=8)
    request_timeout: float = Field(120, gt=0, le=600)
    random_seed: int = 42
    embedding_batch_size: int = Field(16, ge=1, le=128)
    vision_workers: int = Field(2, ge=1, le=8)
    render_dpi: int = Field(150, ge=72, le=300)
    pdf_backend: Literal["unstructured", "pymupdf"] = "unstructured"
    chunking_strategy: Literal["by_title"] = "by_title"
    max_characters: int = Field(4000, ge=500, le=10000)
    new_after_n_chars: int = Field(3800, ge=250)
    combine_text_under_n_chars: int = Field(2000, ge=0)

    @model_validator(mode="after")
    def check_ranges(self) -> Settings:
        if self.top_k > self.retrieval_candidates:
            raise ValueError("TOP_K must be at most RETRIEVAL_CANDIDATES")
        if not self.combine_text_under_n_chars <= self.new_after_n_chars <= self.max_characters:
            raise ValueError("Chunk thresholds must be in ascending order")
        if self.generation_fallback == self.generation_provider or self.vision_fallback == self.vision_provider:
            raise ValueError("Fallback must name a different provider")
        return self

    @classmethod
    def load(cls, root: Path = ROOT, **overrides: Any) -> Settings:
        load_dotenv(root / ".env", override=False)
        values = {name: value for name in cls.model_fields if name != "root"
                  if (value := os.getenv(name.upper(), "").strip())}
        return cls(root=root, **(values | overrides))

    def key(self, provider: Cloud) -> str:
        key = getattr(self, f"{provider}_api_key").get_secret_value()
        if not key:
            raise ValueError(f"Set {provider.upper()}_API_KEY in .env to use {provider}")
        return key

    def model(self, provider: str, task: str) -> str:
        return getattr(self, f"{provider}_{task}_model")

    @property
    def embedding_revision(self) -> str | None:
        if self.embedding_provider != "local":
            return None
        if self.local_embedding_revision:
            return self.local_embedding_revision
        if self.local_embedding_model == "BAAI/bge-small-en-v1.5":
            return "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
        return None

    @property
    def cross_encoder_revision(self) -> str | None:
        if self.reranker_revision:
            return self.reranker_revision
        if self.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2":
            return "233902d25c440f23af6f7d6e94d2946bac0bee0a"
        return None

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def storage(self) -> Path:
        return self.root / "storage"

    def create_dirs(self) -> None:
        for path in (self.raw, self.data / "pages", self.processed, self.data / "evaluation",
                     self.storage / "chromadb", self.root / "results"):
            path.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_jsonl(path: Path, records: list[dict]) -> None:
    atomic_bytes(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
