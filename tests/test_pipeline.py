from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import pytest
import requests
from pydantic import ValidationError

from config import Settings, file_digest, now, read_json, save_json
from download_data import ARCHIVES, FALLBACK, Report, discover, download, fetch, filename, pdf_metadata, report_id, validate_dataset
from embeddings import Embedder, normalized
from evaluation import numerical_score, question_from_rows, ranking_metrics, reference_questions, score_answer
from llm_provider import ProviderError, Providers
from main import make_parser
from pdf_processor import cached_elements, element, load_processed, preprocess, process_report, reporting_periods
from rag_pipeline import Answer, Claim, citation, format_answer
from retriever import Hit, Reranker, Retriever, SparseIndex, reciprocal_rank_fusion
from vector_store import BASELINE, MULTIMODAL, Filters, VectorStore
from vision_processor import Chart, ChartResponse, Point, cached_charts, caption, extract_charts, vision_fingerprint


def pdf_bytes(title="Q3 2026 Update") -> bytes:
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 50), title)
        page = doc.new_page()
        for x, text in [(50, "KEY METRICS"), (220, "Q2-2026"), (340, "Q3-2026")]:
            page.insert_text((x, 50 if x == 50 else 90), text)
        for y, values in [(120, ("Total deliveries", "480,126", "486,532")),
                          (150, ("Storage deployed (GWh)", "13.5", "13.7"))]:
            for x, text in zip((50, 220, 340), values):
                page.insert_text((x, y), text)
        return doc.tobytes()


@pytest.fixture
def settings(tmp_path):
    return Settings(root=tmp_path, max_retries=0, pdf_backend="pymupdf")


@pytest.fixture
def report(settings):
    path = settings.raw / "2026" / filename(2026, "Q3")
    path.parent.mkdir(parents=True)
    path.write_bytes(pdf_bytes())
    row = Report(document_id=report_id(2026, "Q3"), year=2026, quarter="Q3", publication_date="2026-10-21",
                 source_url=FALLBACK[(2026, "Q3")][1], local_path=path.relative_to(settings.raw).as_posix(),
                 page_count=2, file_size=path.stat().st_size, sha256=file_digest(path), download_timestamp=now())
    save_json(settings.raw / "manifest.json", {"documents": [row.model_dump(mode="json")]})
    return row


def response(url, content, status=200, headers=None):
    result = requests.Response()
    result.status_code = status
    result.url = url
    result._content = content
    result.encoding = "utf-8"
    result.headers.update(headers or {})
    return result


@pytest.mark.parametrize("bad", [b"error", b"%PDF-1.7\ntruncated bytes", pdf_bytes("Q2 2026 Update")])
def test_pdf_rejects_invalid_or_wrong_period(bad):
    with pytest.raises(ValueError):
        pdf_metadata(bad, 2026, "Q3")


def test_pdf_identity_and_pages():
    assert pdf_metadata(pdf_bytes(), 2026, "Q3") == 2
    assert pdf_metadata(pdf_bytes("Q4 and FY 2025 Update"), 2025, "Q4") == 2


def archive_html():
    return """<table><tr><th>Year</th><th>Quarter</th><th>Earnings Date</th>
    <th>Production &amp; Delivery</th><th>Shareholder Deck</th></tr>
    <tr><td rowspan="2">2026</td><td>Q3</td><td>Oct 21, 2026</td>
    <td><a href="/wrong.pdf">other</a></td><td><a href="/odd-deck-filename.pdf">Download</a></td></tr>
    <tr><td>Q2</td><td>Jul 22, 2026</td><td></td>
    <td><a href="https://assets-ir.tesla.com/fiscal-q2-v7.pdf">deck</a></td></tr></table>"""


def test_discovery_reads_shareholder_deck_column_and_rowspan():
    found = discover(archive_html(), ARCHIVES[0])
    assert found[2026, "Q3"] == ("2026-10-21", "https://ir.tesla.com/odd-deck-filename.pdf")
    assert found[2026, "Q2"][1].endswith("fiscal-q2-v7.pdf")


def test_download_reuses_pdf_and_retries_corruption(settings, monkeypatch):
    hits = Counter()

    def get(url, **kwargs):
        hits[url] += 1
        if url in ARCHIVES:
            return response(url, archive_html().encode())
        if "If-None-Match" in kwargs["headers"]:
            return response(url, b"", 304)
        if url.endswith("odd-deck-filename.pdf"):
            return response(url, b"", 302, {"Location": "https://assets-ir.tesla.com/actual.pdf"})
        return response(url, pdf_bytes(), headers={"ETag": '"deck-version"'})

    monkeypatch.setattr("download_data.requests.get", get)
    docs = download(settings, year=2026, quarter="Q3")
    first = docs[0]
    saved = settings.raw / first.local_path
    assert validate_dataset(settings, require_all=False)[0].page_count == 2
    assert download(settings, year=2026, quarter="Q3")[0] == first
    assert hits["https://assets-ir.tesla.com/actual.pdf"] == 1
    assert download(settings, year=2026, quarter="Q3", update=True)[0] == first
    saved.write_bytes(b"broken")
    download(settings, year=2026, quarter="Q3")
    assert saved.read_bytes().startswith(b"%PDF-")
    assert hits["https://assets-ir.tesla.com/actual.pdf"] == 2
    with pytest.raises(ValueError, match="Missing required reports"):
        validate_dataset(settings)


def test_fetch_blocks_unofficial_redirect(settings, monkeypatch):
    get = Mock(return_value=response(ARCHIVES[0], b"", 302, {"Location": "https://example.org/report.pdf"}))
    monkeypatch.setattr("download_data.requests.get", get)
    with pytest.raises(ValueError, match="Unexpected Tesla download host"):
        fetch(ARCHIVES[0], settings)
    get.assert_called_once()


def test_fetch_applies_backoff_and_checks_signature(settings, monkeypatch):
    cfg = settings.model_copy(update={"max_retries": 1})
    delay = Mock()
    monkeypatch.setattr("download_data.time.sleep", delay)
    monkeypatch.setattr("download_data.requests.get", Mock(side_effect=[
        response(ARCHIVES[0], b"", 429), response(ARCHIVES[0], b"not PDF")]))
    with pytest.raises(ValueError, match="signature"):
        fetch(ARCHIVES[0], cfg, expect_pdf=True)
    delay.assert_called_once_with(1)


def test_chunks_preserve_period_metadata_and_rows(settings, report):
    rows = process_report(settings, report)
    table = next(row for row in rows if row.category == "table")
    assert table.page_number == 2 and table.publication_date == "2026-10-21"
    assert table.reporting_periods == ["2026-Q2", "2026-Q3"]
    assert table.table_rows[1] == ["Total deliveries", "480,126", "486,532"]
    assert report_id(2026, "Q3") == "tesla-2026-q3"
    assert [r.id for r in process_report(settings, report, force=True)] == [r.id for r in rows]
    assert reporting_periods("3Q-2025 and 2026 Q2, plus Q3'26") == ["2025-Q3", "2026-Q2", "2026-Q3"]


def test_unstructured_title_backend(settings, report):
    cfg = settings.model_copy(update={"pdf_backend": "unstructured"})
    rows = process_report(cfg, report)
    assert any(row.extraction_backend == "unstructured-by-title" for row in rows)


def test_document_cache_key_and_corruption(settings, report):
    original = process_report(settings, report)
    [cache] = list((settings.processed / "documents").rglob("*.json"))
    assert cached_elements(cache, report) == original
    cache.write_text("{bad", encoding="utf-8")
    assert cached_elements(cache, report) is None
    assert process_report(settings, report) == original
    revised = settings.model_copy(update={"max_characters": 4500})
    process_report(revised, report)
    assert len(list((settings.processed / "documents").rglob("*.json"))) == 2
    preprocess(settings, text_only=True, require_all=False)
    assert load_processed(settings)[1]["counts"]["graph"] == 0
    (settings.raw / report.local_path).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="missing or changed"):
        load_processed(settings)


def test_chart_validation_and_precision():
    assert not ChartResponse.model_validate_json('{"graphs": []}').graphs
    graph = Chart(title="Deliveries", chart_type="bars", description="Up", x_axis="Quarters",
                  y_axis="Vehicles", units="vehicles", data_points=[
                      Point(period="Q3 2026", series="Total", value="486,532", precision="exact"),
                      Point(period="Q2 2026", series="Total", value="480,000", precision="estimate")],
                  key_trends=[], financial_insights=[], uncertainties=[])
    assert "(estimate)" in caption(graph)
    with pytest.raises(ValidationError):
        ChartResponse.model_validate_json('{"graphs":[{"title":"incomplete"}]}')


def test_chart_cache_resumes_failed_page(settings, report):
    calls = []
    service = Mock()

    def generate(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ProviderError("rate limited")
        return ChartResponse(graphs=[]), "gemini", settings.gemini_vision_model

    service.generate.side_effect = generate
    cfg = settings.model_copy(update={"vision_workers": 1})
    result, errors = extract_charts(cfg, report, service)
    assert not result and errors == {2: "rate limited"}
    assert read_json(next(settings.processed.rglob("failed_pages.json"))) == {"2": "rate limited"}
    assert cached_charts(next(settings.processed.rglob("001.json"))) is not None
    assert extract_charts(cfg, report, service) == ([], {})
    assert len(calls) == 3
    other = cfg.model_copy(update={"gemini_vision_model": "gemini-3.1-flash-lite"})
    assert vision_fingerprint(cfg) != vision_fingerprint(other)


def test_dimension_isolation_and_embedding_cache(settings):
    encoder = Mock(return_value=[[3.0, 4.0]])
    embedder = Embedder(settings, encoder=encoder)
    assert embedder.encode(["alpha"])[0] == pytest.approx([0.6, 0.8])
    assert embedder.encode(["alpha"])[0] == pytest.approx([0.6, 0.8])
    assert embedder.dimension == 2
    encoder.assert_called_once()
    with pytest.raises(ValueError, match="dimensions"):
        Embedder(settings, encoder=lambda texts, query: [[1, 2, 3]]).encode(["beta"])
    changed = settings.model_copy(update={"local_embedding_model": "different-space"})
    assert len(Embedder(changed, encoder=lambda texts, query: [[1, 2, 3]]).encode(["alpha"])[0]) == 3
    with pytest.raises(ValueError, match="norm"):
        normalized([[0, 0]])


def test_chroma_incremental_build_and_mode_filters(settings, report):
    text = element(report, 1, "text", "Financial", "revenue and cash flow", backend="test")
    chart = element(report, 2, "graph", "Deliveries", "vehicle delivery trend", backend="test")
    embedder = Embedder(settings, encoder=lambda texts, query: [[len(value), 1] for value in texts])
    store = VectorStore(settings, embedder)
    first = store.build([text, chart], "version-one")
    assert first["collections"] == {BASELINE: 1, MULTIMODAL: 2}
    graph_hits = store.search(MULTIMODAL, [0.7, 0.7], Filters(year=2026, quarter="Q3", category="graph"), 10)
    assert [key for key, _ in graph_hits] == [chart.id]
    retrieved = Retriever(settings, [text, chart], store, embedder)
    assert not retrieved.search("deliveries", mode="baseline", filters=Filters(category="graph"))
    assert store.build([text], "version-two")["collections"][MULTIMODAL] == 1
    with pytest.raises(ValueError, match="stale"):
        store.verify("version-one")
    changed = settings.model_copy(update={"local_embedding_model": "different-space"})
    new_embedder = Embedder(changed, encoder=lambda texts, query: [[0, 1, 2] for _ in texts])
    alternative = VectorStore(changed, new_embedder)
    with pytest.raises(ValueError, match="Embedding configuration changed"):
        alternative.verify("version-two")
    assert alternative.build([text], "version-two")["embedding_dimension"] == 3
    with pytest.raises(ValueError, match="Duplicate"):
        store.build([text, text], "duplicate")


def test_bm25_handles_financial_numbers_and_filters(report):
    first = element(report, 1, "table", "Production", "480,126 deliveries in Q2-2026", backend="test")
    second = element(report, 2, "text", "Revenue", "revenue grew by $6,981 million", backend="test")
    index = SparseIndex([first, second])
    assert index.search("480,126 deliveries", Filters(category="table"), 3)[0][0] == first.id
    assert not index.search("480,126 deliveries", Filters(category="graph"), 3)


def test_rank_fusion_and_cross_encoder_order(settings, report):
    assert list(reciprocal_rank_fusion(["a", "b"], ["c", "b"]))[0] == "b"
    assert reciprocal_rank_fusion(["a", "a"])["a"] == pytest.approx(1 / 61)
    one = Hit(element(report, 1, "text", "Financial", "revenue", backend="test"))
    two = Hit(element(report, 2, "text", "Deliveries", "deliveries", backend="test"))
    model = Mock(return_value=[0.1, 0.9])
    assert Reranker(settings, model).rank("how many deliveries?", [one, two]) == [two, one]
    assert two.rerank == 0.9 and model.called


def test_recall_mrr_ndcg_and_missing_chart_gold():
    result = ranking_metrics(["irrelevant", "a", "b"], {"a", "b"})
    assert result["recall@1"] == 0
    assert result["recall@3"] == 1
    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["mrr"] == 0.5 and result["hit_rate@3"] == 1
    assert 0 < result["ndcg@3"] < 1
    assert ranking_metrics(["text"], {"graph"})["recall@10"] == 0


def test_numeric_scoring_and_guarded_citations(report):
    assert numerical_score("cash flow of $1.531B", ["1531 million"]) == 1
    assert numerical_score("a gain of $1.531B", ["-1531 million"]) == 0
    assert numerical_score("1,531 GWh", ["1531 million"]) == 0
    hit = Hit(element(report, 2, "table", "Results", "revenue evidence", backend="test"))
    assert citation(hit.element) == "[Source: Tesla Q3 2026 Investor Report, PDF page 2]"
    good = Answer(claims=[Claim(text="A supported statement.", evidence_ids=["E1"])], limitation="")
    assert good.claims[0].text in format_answer(good, [hit])
    bad = Answer(claims=[Claim(text="A fabricated reference.", evidence_ids=["E9"])], limitation="")
    with pytest.raises(ValueError, match="outside the retrieved evidence"):
        format_answer(bad, [hit])
    question = question_from_rows("How many vehicles?", "2", [hit.element], "table", "easy",
                                  "heldout", numbers=["2"])
    report_page = (hit.element.document_id, hit.element.page_number)
    result = {"answer": format_answer(good, [hit]), "claims": [good.claims[0].model_dump()],
              "evidence": [{"evidence_id": "E1", "document_id": report_page[0], "page_number": report_page[1]}]}
    assert score_answer(result, question, {report_page}, None)["numerical_value_match"] == 0


def test_references_require_reapproval_if_the_pdf_changes(settings, report):
    row = element(report, 1, "text", "Cover", "Quarterly presentation", backend="test")
    fixture = settings.root / "review.json"
    save_json(fixture, [{"question": "What does this cover say?", "answer": "Quarterly presentation",
                        "category": "text", "difficulty": "easy",
                        "evidence": [[report.document_id, 1, "Quarterly presentation"]],
                        "source_pdf_sha256": {report.document_id: report.sha256}}])
    refs = reference_questions(fixture, [row], {report.document_id: {"sha256": report.sha256}})
    assert refs[0].relevant_chunk_ids == [row.id]
    with pytest.raises(ValueError, match="changed"):
        reference_questions(fixture, [row], {report.document_id: {"sha256": "changed"}})


@pytest.mark.parametrize("provider", ["gemini", "openrouter"])
def test_missing_api_key_is_actionable(settings, provider):
    with pytest.raises(ValueError, match=provider.upper() + "_API_KEY"):
        Providers(settings).client(provider)


def test_gemini_embedding_two_uses_separate_content_objects(settings, monkeypatch):
    providers = Providers(settings)
    request = Mock(return_value=SimpleNamespace(embeddings=[
        SimpleNamespace(values=[1, 0]), SimpleNamespace(values=[0, 1])]))
    monkeypatch.setattr(providers, "validate", lambda *args, **kwargs: {})
    monkeypatch.setattr(providers, "client", lambda _: SimpleNamespace(models=SimpleNamespace(embed_content=request)))
    assert providers.embed("gemini", "gemini-embedding-2", ["one", "two"], query=False) == [[1, 0], [0, 1]]
    args = request.call_args.kwargs
    assert len(args["contents"]) == 2
    assert args["contents"][0].parts[0].text == "title: none | text: one"


def test_openrouter_validates_structured_capability_before_call(settings, monkeypatch):
    providers = Providers(settings)
    monkeypatch.setattr(providers, "client", Mock())
    providers.catalogs["models"] = {"org/model": {"architecture": {"output_modalities": ["text"]},
                                                 "supported_parameters": []}}
    with pytest.raises(ProviderError, match="structured"):
        providers.validate("openrouter", "org/model", "text", structured=True)


def test_gemini_mocked_vision_structured_round_trip(settings, monkeypatch):
    providers = Providers(settings)
    fake = Mock(return_value=SimpleNamespace(text='{"graphs": []}', usage_metadata=None))
    monkeypatch.setattr(providers, "client", lambda _: SimpleNamespace(models=SimpleNamespace(generate_content=fake)))
    monkeypatch.setattr(providers, "validate", lambda *args, **kwargs: {})
    result, provider, model = providers.generate("system", "prompt", image=b"mock-image", schema=ChartResponse)
    assert result.graphs == [] and provider == "gemini" and model == settings.gemini_vision_model
    assert fake.call_args.kwargs["config"].response_mime_type == "application/json"
    assert providers.usage_snapshot()[f"{provider}:{model}:vision"]["requests"] == 1


def test_openrouter_mocked_schema_and_explicit_fallback(settings, monkeypatch):
    settings = settings.model_copy(update={"generation_fallback": "gemini"})
    providers = Providers(settings)
    router = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"claims": [], "limitation": "Insufficient evidence"}'))], usage=None))
    monkeypatch.setattr(providers, "client", lambda provider: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=router))))
    monkeypatch.setattr(providers, "validate", lambda *args, **kwargs: {"supported_parameters": ["structured_outputs"]})
    result, provider, _ = providers.generate("system", "question", schema=Answer)
    assert provider == "openrouter" and result.limitation == "Insufficient evidence"
    assert router.call_args.kwargs["response_format"]["json_schema"]["strict"] is True

    gemini = Mock(return_value=SimpleNamespace(text='{"claims": [], "limitation": "Fallback"}'))
    monkeypatch.setattr(providers, "client", lambda _: SimpleNamespace(models=SimpleNamespace(generate_content=gemini)))

    def availability(provider, *args, **kwargs):
        if provider == "openrouter":
            raise ProviderError("Temporary provider failure")
        return {}

    monkeypatch.setattr(providers, "validate", availability)
    result, provider, _ = providers.generate("system", "question", schema=Answer)
    assert provider == "gemini" and result.limitation == "Fallback"


@pytest.mark.parametrize("argv,command", [
    (["download", "--year", "2025", "--quarter", "q3"], "download"),
    (["--verbose", "setup", "--text-only"], "setup"),
    (["ask", "How many deliveries?", "--retrieve-only", "--top-k", "3"], "ask"),
    (["generate-eval", "--num-questions", "100"], "generate-eval"),
    (["evaluate", "--retrieve-only"], "evaluate"),
    (["chat", "--provider", "gemini"], "chat"),
    (["stats"], "stats"),
    (["check-config", "--offline"], "check-config"),
])
def test_cli_parsing(argv, command):
    args = make_parser().parse_args(argv)
    assert args.command == command
    if command == "download":
        assert (args.year, args.quarter) == (2025, "Q3")
