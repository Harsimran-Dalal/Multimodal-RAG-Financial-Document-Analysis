"""Gemini and OpenRouter clients with capability checks and bounded retries."""
from __future__ import annotations

import base64
import logging
import threading
import time
from collections import defaultdict
from typing import Callable, TypeVar

import httpx
import requests
from pydantic import BaseModel, ValidationError

from config import Cloud, Settings

LOG = logging.getLogger(__name__)
ROUTER = "https://openrouter.ai/api/v1"
GEMINI_JSON_IMAGE = {"gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash",
                     "gemini-3.1-flash-lite", "gemini-3-flash-preview", "gemini-3.1-pro-preview",
                     "gemini-2.5-flash-lite"}
T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """A sanitized failure that never embeds API keys or provider response bodies."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class Providers:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.clients: dict[str, object] = {}
        self.catalogs: dict[str, object] = {}
        self.authenticated: set[str] = set()
        self.lock = threading.RLock()
        self.usage: dict[str, dict] = defaultdict(lambda: {
            "requests": 0, "failed_requests": 0, "input_tokens": 0, "output_tokens": 0,
            "reported_usage_requests": 0, "priced_requests": 0, "estimated_cost_usd": 0.0,
            "returned_model_versions": [],
        })

    def client(self, provider: Cloud):
        with self.lock:
            if provider not in self.clients:
                key = self.settings.key(provider)
                if provider == "gemini":
                    from google import genai
                    from google.genai import types

                    self.clients[provider] = genai.Client(api_key=key, http_options=types.HttpOptions(
                        timeout=int(self.settings.request_timeout * 1000),
                        retry_options=types.HttpRetryOptions(attempts=1)))
                else:
                    from openai import OpenAI

                    self.clients[provider] = OpenAI(base_url=ROUTER, api_key=key,
                                                    timeout=self.settings.request_timeout, max_retries=0)
            return self.clients[provider]

    def _safe_call(self, provider: Cloud, operation: Callable):
        from google.genai.errors import APIError
        from openai import APIConnectionError, APIStatusError

        try:
            return operation()
        except (APIError, APIStatusError, requests.HTTPError) as exc:
            if isinstance(exc, requests.HTTPError):
                status = exc.response.status_code
            else:
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            retryable = isinstance(status, int) and (status in {408, 429} or status >= 500)
            raise ProviderError(f"{provider} request failed (HTTP {status or 'unknown'})", retryable) from None
        except (APIConnectionError, httpx.TransportError, requests.ConnectionError, requests.Timeout):
            raise ProviderError(f"{provider} connection or timeout failure", True) from None

    def _retry(self, operation: Callable):
        for attempt in range(self.settings.max_retries + 1):
            try:
                return operation()
            except ProviderError as exc:
                if not exc.retryable or attempt >= self.settings.max_retries:
                    raise
                delay = min(2 ** attempt, 30)
                LOG.warning("%s. Retrying in %s seconds.", exc, delay)
                time.sleep(delay)
        raise AssertionError("Retry loop exhausted")

    def validate(self, provider: Cloud, model: str, task: str, *, structured: bool = False) -> dict:
        """Validate model existence and capability before paid inference."""
        with self.lock:
            client = self.client(provider)
            if provider == "gemini":
                if "gemini" not in self.catalogs:
                    records = self._retry(lambda: self._safe_call(provider, lambda: list(client.models.list())))
                    self.catalogs["gemini"] = {item.name.removeprefix("models/"): item for item in records}
                item = self.catalogs["gemini"].get(model.removeprefix("models/"))
                if item is None:
                    raise ProviderError(f"Gemini model {model} is absent from your authenticated catalog")
                actions = {action.lower() for action in (item.supported_actions or [])}
                required = "embedcontent" if task == "embedding" else "generatecontent"
                if required not in actions and not (task == "embedding" and "batchembedcontents" in actions):
                    raise ProviderError(f"Gemini model {model} does not advertise {required}")
                if (task == "vision" or structured) and model.removeprefix("models/") not in GEMINI_JSON_IMAGE:
                    raise ProviderError(f"Gemini model {model} has no documented image/JSON capability in this application")
                return {}
            route = "embeddings/models" if task == "embedding" else "models"
            if route not in self.catalogs:
                def fetch_catalog():
                    response = requests.get(f"{ROUTER}/{route}", timeout=self.settings.request_timeout)
                    response.raise_for_status()
                    try:
                        return response.json()["data"]
                    except (ValueError, KeyError, TypeError):
                        raise ProviderError("OpenRouter returned an invalid model catalog", True) from None
                records = self._retry(lambda: self._safe_call(provider, fetch_catalog))
                self.catalogs[route] = {item["id"]: item for item in records}
            item = self.catalogs[route].get(model)
            if not item:
                raise ProviderError(f"OpenRouter model {model} is absent from its {route} catalog")
            architecture = item.get("architecture", {})
            if task != "embedding" and "text" not in architecture.get("output_modalities", []):
                raise ProviderError(f"OpenRouter model {model} does not generate text")
            if task == "vision" and "image" not in architecture.get("input_modalities", []):
                raise ProviderError(f"OpenRouter model {model} does not accept images")
            if structured and not {"structured_outputs", "response_format"}.intersection(item.get("supported_parameters", [])):
                raise ProviderError(f"OpenRouter model {model} does not advertise structured responses")
            self.check_access(provider)
            return item

    def check_access(self, provider: Cloud) -> None:
        """Verify credentials without requesting inference or returning account information."""
        if provider == "gemini":
            # Model discovery is already an authenticated request.
            return
        with self.lock:
            if provider in self.authenticated:
                return
            key = self.settings.key(provider)

            def check() -> None:
                response = requests.get(f"{ROUTER}/key", headers={"Authorization": f"Bearer {key}"},
                                        timeout=self.settings.request_timeout, allow_redirects=False)
                if response.is_redirect:
                    raise ProviderError("OpenRouter key check unexpectedly redirected")
                response.raise_for_status()

            self._retry(lambda: self._safe_call(provider, check))
            self.authenticated.add(provider)

    def _record(self, provider: Cloud, model: str, task: str, operation: Callable,
                catalog: dict, parser: Callable | None = None):
        name = f"{provider}:{model}:{task}"
        with self.lock:
            self.usage[name]["requests"] += 1
        try:
            result = self._safe_call(provider, operation)
        except ProviderError:
            with self.lock:
                self.usage[name]["failed_requests"] += 1
            raise
        resolved = getattr(result, "model_version", None) or getattr(result, "model", None)
        if isinstance(resolved, str) and resolved:
            with self.lock:
                versions = self.usage[name]["returned_model_versions"]
                if resolved not in versions:
                    versions.append(resolved)
        usage = getattr(result, "usage", None) or getattr(result, "usage_metadata", None)
        if usage:
            incoming = getattr(usage, "prompt_tokens", None) or getattr(usage, "prompt_token_count", 0) or 0
            outgoing = getattr(usage, "completion_tokens", None)
            if outgoing is None:
                outgoing = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
            cost = getattr(usage, "cost", None)
            pricing = catalog.get("pricing", {})
            if cost is None and pricing.get("prompt") is not None and pricing.get("completion") is not None:
                cost = incoming * float(pricing["prompt"]) + outgoing * float(pricing["completion"])
            with self.lock:
                row = self.usage[name]
                row["input_tokens"] += incoming
                row["output_tokens"] += outgoing
                row["reported_usage_requests"] += 1
                if cost is not None:
                    row["priced_requests"] += 1
                    row["estimated_cost_usd"] += float(cost)
        if parser:
            try:
                return parser(result)
            except (ValidationError, ValueError, IndexError, TypeError, AttributeError) as exc:
                with self.lock:
                    self.usage[name]["failed_requests"] += 1
                raise ProviderError(f"{provider} returned an empty or invalid structured response ({type(exc).__name__})",
                                    True) from None
        return result

    def generate(self, system: str, prompt: str, *, provider: Cloud | None = None,
                 model: str | None = None, image: bytes | None = None,
                 schema: type[T] | None = None) -> tuple[str | T, str, str]:
        task = "vision" if image is not None else "text"
        primary = provider or (self.settings.vision_provider if image is not None else self.settings.generation_provider)
        fallback = self.settings.vision_fallback if image is not None else self.settings.generation_fallback
        for route in dict.fromkeys([primary, fallback]):
            if route is None:
                continue
            chosen = model if route == primary and model else self.settings.model(route, task)
            try:
                catalog = self.validate(route, chosen, task, structured=schema is not None)
                client = self.client(route)

                def parse(result):
                    raw = result.text if route == "gemini" else result.choices[0].message.content
                    if not raw or not raw.strip():
                        raise ValueError("empty response")
                    return schema.model_validate_json(raw) if schema else raw

                def request():
                    if route == "gemini":
                        from google.genai import types

                        parts = [types.Part.from_text(text=prompt)]
                        if image is not None:
                            parts.append(types.Part.from_bytes(data=image, mime_type="image/png"))
                        options = dict(system_instruction=system, temperature=self.settings.temperature)
                        if schema:
                            options.update(response_mime_type="application/json",
                                           response_json_schema=schema.model_json_schema())
                        return client.models.generate_content(model=chosen, contents=parts,
                                                              config=types.GenerateContentConfig(**options))
                    parts = [{"type": "text", "text": prompt}]
                    if image is not None:
                        encoded = base64.b64encode(image).decode("ascii")
                        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
                    options = {}
                    if "temperature" in catalog.get("supported_parameters", []):
                        options["temperature"] = self.settings.temperature
                    if schema:
                        if "structured_outputs" in catalog.get("supported_parameters", []):
                            options["response_format"] = {"type": "json_schema", "json_schema": {
                                "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}}
                        else:
                            options["response_format"] = {"type": "json_object"}
                            parts[0]["text"] += "\nReturn JSON conforming to " + str(schema.model_json_schema())
                        options["extra_body"] = {"provider": {"require_parameters": True}}
                    return client.chat.completions.create(
                        model=chosen, messages=[{"role": "system", "content": system},
                                               {"role": "user", "content": parts}], **options)

                answer = self._retry(lambda: self._record(route, chosen, task, request, catalog, parse))
                return answer, route, chosen
            except (ProviderError, ValueError) as exc:
                if route != primary or not fallback or fallback == primary:
                    raise
                LOG.warning("Primary %s unavailable (%s). Trying configured fallback %s.", route, exc, fallback)
        raise AssertionError("No provider configured")

    def embed(self, provider: Cloud, model: str, texts: list[str], *, query: bool) -> list[list[float]]:
        catalog = self.validate(provider, model, "embedding")
        client = self.client(provider)

        def request():
            if provider == "gemini":
                from google.genai import types

                if model.removeprefix("models/") == "gemini-embedding-2":
                    prefix = "task: search result | query: " if query else "title: none | text: "
                    contents = [types.Content(parts=[types.Part.from_text(text=prefix + text)]) for text in texts]
                    return client.models.embed_content(model=model, contents=contents)
                config = types.EmbedContentConfig(task_type="RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT")
                return client.models.embed_content(model=model, contents=texts, config=config)
            return client.embeddings.create(model=model, input=texts, encoding_format="float")

        def parse(result):
            if provider == "gemini":
                vectors = [embedding.values for embedding in result.embeddings]
            else:
                vectors = [entry.embedding for entry in sorted(result.data, key=lambda item: item.index)]
            if len(vectors) != len(texts) or not all(vectors):
                raise ValueError("Embedding response did not include a vector for each input")
            return vectors

        return self._retry(lambda: self._record(provider, model, "embedding", request, catalog, parse))

    def usage_snapshot(self) -> dict:
        with self.lock:
            return {name: row | {"returned_model_versions": sorted(row["returned_model_versions"])}
                    for name, row in self.usage.items()}
