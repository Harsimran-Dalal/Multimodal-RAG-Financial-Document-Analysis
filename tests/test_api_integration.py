"""Opt-in smoke tests. Run only with RUN_API_TESTS=1 and your own keys."""
import os

import pytest

from config import Settings
from llm_provider import Providers
from rag_pipeline import Answer
from vision_processor import ChartResponse, VISION_PROMPT

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_API_TESTS") != "1", reason="external API calls are opt-in"),
]


@pytest.mark.parametrize("provider", ["gemini", "openrouter"])
def test_real_structured_text(provider):
    settings = Settings.load(max_retries=0)
    try:
        settings.key(provider)
    except ValueError:
        pytest.skip(f"{provider} key unavailable")
    service = Providers(settings)
    output, actual, _ = service.generate(
        "Return the requested JSON structure.",
        'Set "claims" to an empty array and "limitation" to "insufficient context".',
        provider=provider, schema=Answer)
    assert isinstance(output, Answer)
    assert actual == provider


def test_real_gemini_embedding_two():
    settings = Settings.load(max_retries=0)
    try:
        settings.key("gemini")
    except ValueError:
        pytest.skip("Gemini key unavailable")
    vectors = Providers(settings).embed(
        "gemini", settings.gemini_embedding_model, ["operating income", "vehicle deliveries"], query=False)
    assert len(vectors) == 2 and len(vectors[0]) == len(vectors[1]) > 1


def test_real_gemini_vision_on_blank_page():
    import pymupdf

    settings = Settings.load(max_retries=0)
    try:
        settings.key("gemini")
    except ValueError:
        pytest.skip("Gemini key unavailable")
    with pymupdf.open() as pdf:
        image = pdf.new_page(width=300, height=200).get_pixmap().tobytes("png")
    result, provider, _ = Providers(settings).generate(
        "You are extracting charts from slide images.", VISION_PROMPT,
        provider="gemini", image=image, schema=ChartResponse)
    assert provider == "gemini" and not result.graphs
