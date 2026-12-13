"""Page-aware title chunking and structured financial table extraction."""
from __future__ import annotations

import logging
import re
from collections import Counter
from importlib import metadata
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from config import (SCHEMA_VERSION, Category, Quarter, Settings, digest, file_digest, now, read_json,
                    read_jsonl, save_json, save_jsonl)
from download_data import Report, validate_dataset
from llm_provider import Providers
from vision_processor import caption, extract_charts, vision_fingerprint

LOG = logging.getLogger(__name__)
PERIOD = re.compile(r"\b(?:Q([1-4])\s*[-–/'’]?\s*(20\d{2}|\d{2})|([1-4])Q\s*[-–/'’]?\s*(20\d{2}|\d{2})|(20\d{2})\s*[-–/]?\s*Q([1-4]))\b", re.I)
NUMBER = re.compile(r"^[\s$€£(−+\-]*[\d,.]+(?:%|\s*bp)?\)?$", re.I)


class Element(BaseModel):
    id: str
    document_id: str
    source_document: str
    year: int
    quarter: Quarter
    publication_date: str
    page_number: int = Field(ge=1)
    category: Category
    section: str
    text: str = Field(min_length=1)
    source_url: str
    image_path: str | None = None
    reporting_periods: list[str] = Field(default_factory=list)
    table_rows: list[list[str]] | None = None
    extraction_backend: str
    vision_provider: str | None = None
    vision_model: str | None = None


def reporting_periods(text: str) -> list[str]:
    periods = set()
    for match in PERIOD.finditer(text):
        q1, y1, q2, y2, y3, q3 = match.groups()
        year = y1 or y2 or y3
        periods.add(f"{int(year) + (2000 if len(year) == 2 else 0)}-Q{q1 or q2 or q3}")
    periods.update(f"{year}-FY" for year in re.findall(r"\bFY\s*[-–]?\s*(20\d{2})\b", text, re.I))
    return sorted(periods)


def element(report: Report, page: int, category: Category, section: str, text: str, *, occurrence: int = 0,
            backend: str, rows: list[list[str]] | None = None, image: str | None = None,
            provider: str | None = None, model: str | None = None) -> Element:
    text = text.strip()
    identity = digest([SCHEMA_VERSION, report.document_id, page, category, section, text, occurrence])
    periods = set(reporting_periods(text))
    if rows:
        periods.update(f"{value}-FY" for value in rows[0][1:] if re.fullmatch(r"20\d{2}", value))
    return Element(id=identity, document_id=report.document_id, source_document=Path(report.local_path).name,
                   year=report.year, quarter=report.quarter, publication_date=report.publication_date.isoformat(),
                   page_number=page, category=category, section=section, text=text, source_url=report.source_url,
                   image_path=image, reporting_periods=sorted(periods), table_rows=rows,
                   extraction_backend=backend, vision_provider=provider, vision_model=model)


def clean(value: str | None) -> str:
    return " ".join((value or "").replace("\u00ad", "").split())


def normalize_title(value: str) -> str:
    return " ".join(re.sub(r"(?<![A-Za-z])(?:[A-Z] ){2,}[A-Z](?![A-Za-z])",
                           lambda m: m.group().replace(" ", ""), word)
                    for word in re.split(r" {3,}", value.strip()))


def page_lines(page) -> list[tuple[float, list[tuple[float, float, str]], float]]:
    """Combine text runs with matching vertical centers into visual rows."""
    raw = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if text:
                    x0, y0, x1, y1 = span["bbox"]
                    raw.append(((y0 + y1) / 2, x0, x1, text, span["size"]))
    rows = []
    for y, x0, x1, text, size in sorted(raw):
        if not rows or y - rows[-1][0] > 3:
            rows.append((y, [], size))
        rows[-1][1].append((x0, x1, text))
    return [(y, sorted(spans), size) for y, spans, size in rows]


def page_section(lines) -> str:
    for _, spans, _ in lines[:12]:
        if len(spans) > 4:
            continue
        text = " ".join(part[2] for part in spans)
        if text.isupper() and 4 <= len(text) <= 100 and not re.search(r"\d", text):
            if re.search(r"(?:[A-Z] ){3,}", text):
                text = " ".join(normalize_title(part[2]) for part in spans)
            if len(text) > 4 and text != "TESLA":
                return clean(text)
    return "Slide"


def quarter_table(lines) -> list[list[list[str]]]:
    """Recover right-aligned financial columns from printed period headers."""
    tables = []
    for header, (_, spans, _) in enumerate(lines):
        if len(spans) < 2:
            continue
        dates = [(x1, clean(text)) for _, x1, text in spans if PERIOD.fullmatch(clean(text))]
        if len(dates) < 2:
            continue
        first_column = next(x0 for x0, _, text in spans if PERIOD.fullmatch(clean(text)))
        labels = [text for x0, _, text in spans if x0 < first_column - 2]
        columns = [(x1, clean(text)) for x0, x1, text in spans if x0 >= first_column - 2]
        if any(label not in {"YoY", "QoQ", "TTM"} and not PERIOD.fullmatch(label) for _, label in columns):
            continue
        rows = [[" ".join(labels) or "Metric", *[label for _, label in columns]]]
        if header and len(lines[header - 1][1]) == 1:
            units = lines[header - 1][1][0][2]
            if re.search(r"millions|thousands|billions|Unaudited|except |in USD", units, re.I):
                rows[0][0] = f"{rows[0][0]} {clean(units)}"
        gap = 0
        for _, cells, _ in lines[header + 1:]:
            if any(PERIOD.fullmatch(clean(text)) for _, _, text in cells):
                break
            values = [""] * len(columns)
            label_parts = []
            for x0, x1, text in cells:
                text = clean(text)
                if x0 < first_column - 8:
                    label_parts.append(text)
                elif NUMBER.fullmatch(text) or text in {"-", "–", "—", "N/A", "n/a", "NM"}:
                    index = min(range(len(columns)), key=lambda i: abs(columns[i][0] - x1))
                    values[index] = " ".join(filter(None, [values[index], text]))
            if label_parts and sum(bool(v) for v in values) >= 2:
                rows.append([" ".join(label_parts), *values])
                gap = 0
            else:
                gap += 1
                if gap > 5:
                    break
        if len(rows) >= 3:
            tables.append(rows)
    return tables


def table_rows(page, lines) -> list[list[list[str]]]:
    aligned = quarter_table(lines)
    try:
        geometric = []
        for table in page.find_tables().tables:
            rows = [[clean(cell) for cell in row] for row in table.extract()]
            if len(rows) >= 3 and sum(bool(v) for v in rows[0]) >= 2 and len(rows[0]) >= 2:
                geometric.append(rows)
        # Prefer a complete period header, even when geometric rules find a fragment.
        return aligned or geometric
    except (ValueError, RuntimeError) as exc:
        LOG.warning("Table geometry failed on PDF page %d: %s", page.number + 1, exc)
        return aligned


def serialize_table(rows: list[list[str]], section: str, limit: int) -> list[tuple[str, list[list[str]]]]:
    header, *body = rows
    label = section + "\n" + " | ".join(header)
    size = len(label)
    block = []
    result = []
    for row in body:
        length = len(" | ".join(row)) + 1
        if block and size + length > limit:
            result.append((label + "\n" + "\n".join(" | ".join(r) for r in block), [header, *block]))
            block, size = [], len(label)
        block.append(row)
        size += length
    if block:
        result.append((label + "\n" + "\n".join(" | ".join(r) for r in block), [header, *block]))
    return result


def text_chunks(page, section: str, settings: Settings) -> tuple[list[str], str]:
    blocks = [clean(block[4]) for block in page.get_text("blocks", sort=True) if block[6] == 0 and clean(block[4])]
    if not blocks:
        return [], "pymupdf"
    if settings.pdf_backend == "unstructured":
        try:
            from unstructured.chunking.title import chunk_by_title
            from unstructured.documents.elements import NarrativeText, Title

            entries = [Title(text=section)] if section != "Slide" else []
            entries.extend((Title if b.isupper() and len(b) < 100 else NarrativeText)(text=b) for b in blocks)
            chunks = chunk_by_title(entries, max_characters=settings.max_characters,
                                    new_after_n_chars=settings.new_after_n_chars,
                                    combine_text_under_n_chars=settings.combine_text_under_n_chars)
            return [str(chunk) for chunk in chunks if str(chunk).strip()], "unstructured-by-title"
        except (ImportError, OSError) as exc:
            LOG.warning("Unstructured unavailable. Using PyMuPDF page text (%s).", type(exc).__name__)
    import textwrap

    chunks = textwrap.wrap(" ".join(blocks), width=settings.new_after_n_chars, break_long_words=False,
                           break_on_hyphens=False)
    return chunks, "pymupdf"


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def text_fingerprint(settings: Settings) -> str:
    return digest([SCHEMA_VERSION, package_version("unstructured"), pymupdf.VersionBind,
                   settings.pdf_backend, settings.chunking_strategy, settings.max_characters,
                   settings.new_after_n_chars, settings.combine_text_under_n_chars])


def cached_elements(path: Path, report: Report) -> list[Element] | None:
    if not path.is_file():
        return None
    try:
        data = read_json(path)
        result = [Element.model_validate(row) for row in data["elements"]]
        if data["sha256"] != report.sha256 or not result or any(
                row.document_id != report.document_id or row.page_number > report.page_count for row in result):
            raise ValueError("Invalid document cache")
        return result
    except (OSError, ValueError, KeyError, TypeError):
        LOG.warning("Rebuilding invalid extraction cache %s", path.name)
        return None


def process_report(settings: Settings, report: Report, *, force: bool = False) -> list[Element]:
    key = digest([text_fingerprint(settings), report.sha256, report.source_url, report.publication_date.isoformat()])
    path = settings.processed / "documents" / report.document_id / f"{key}.json"
    if not force and (cached := cached_elements(path, report)) is not None:
        return cached

    elements = []
    with pymupdf.open(settings.raw / report.local_path) as pdf:
        for page in pdf:
            page_number = page.number + 1
            lines = page_lines(page)
            section = page_section(lines)
            text, backend = text_chunks(page, section, settings)
            for i, chunk in enumerate(text):
                elements.append(element(report, page_number, "text", section, chunk, occurrence=i, backend=backend))
            tables = table_rows(page, lines)
            for i, (value, rows) in enumerate(chunk for table in tables
                                              for chunk in serialize_table(table, section, settings.max_characters)):
                elements.append(element(report, page_number, "table", section, value, occurrence=i,
                                        backend="pymupdf-table", rows=rows))
    if not elements:
        raise ValueError(f"No usable elements extracted from {report.document_id}")
    save_json(path, {"sha256": report.sha256, "elements": [row.model_dump(mode="json") for row in elements]})
    return elements


def preprocess(settings: Settings, *, text_only: bool = False, force: bool = False,
               require_all: bool = True) -> dict:
    settings.create_dirs()
    reports = validate_dataset(settings, require_all=require_all)
    providers = Providers(settings)
    elements = []
    failures = {}
    for report in reports:
        LOG.info("Extracting %s (%d PDF pages)", report.document_id, report.page_count)
        elements.extend(process_report(settings, report, force=force))
        if text_only:
            continue
        charts, failed = extract_charts(settings, report, providers, force=force)
        if failed:
            failures[report.document_id] = failed
        serial = Counter()
        for page, chart, path, provider, model in charts:
            elements.append(element(report, page, "graph", chart.title or "Chart", caption(chart),
                                    occurrence=serial[page], backend="vision", provider=provider, model=model,
                                    image=path.relative_to(settings.root).as_posix()))
            serial[page] += 1

    counts = Counter(row.category for row in elements)
    manifest = {"schema_version": SCHEMA_VERSION, "created_at": now(), "documents": {
                    report.document_id: {"sha256": report.sha256, "pages": report.page_count,
                                         "publication_date": report.publication_date.isoformat(),
                                         "source_url": report.source_url} for report in reports},
                "pages": sum(report.page_count for report in reports),
                "counts": {name: counts[name] for name in ("text", "table", "graph")},
                "extraction_config": text_fingerprint(settings),
                "vision_config": None if text_only else vision_fingerprint(settings),
                "embedding_config": [settings.embedding_provider, settings.model(settings.embedding_provider, "embedding"),
                                     settings.embedding_revision],
                "failed_vision_pages": failures, "provider_usage": providers.usage_snapshot(), "text_only": text_only}
    rows = [row.model_dump(mode="json") for row in elements]
    for category in ("text", "table", "graph", "all"):
        subset = [row for row in rows if category == "all" or row["category"] == category]
        save_jsonl(settings.processed / f"{category}_elements.jsonl", subset)
    manifest["elements_sha256"] = file_digest(settings.processed / "all_elements.jsonl")
    save_json(settings.processed / "manifest.json", manifest)
    return manifest


def load_processed(settings: Settings) -> tuple[list[Element], dict]:
    path = settings.processed / "all_elements.jsonl"
    try:
        manifest = read_json(settings.processed / "manifest.json")
        if manifest["schema_version"] != SCHEMA_VERSION or manifest["elements_sha256"] != file_digest(path):
            raise ValueError("Processed cache is out of sync. Rerun preprocess.")
        rows = [Element.model_validate(row) for row in read_jsonl(path)]
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("Processed data unavailable. Run preprocess first.") from exc
    from download_data import load_manifest
    raw = {}
    for key, report in load_manifest(settings).items():
        path = settings.raw / report.local_path
        if not path.is_file() or file_digest(path) != report.sha256:
            raise ValueError(f"The raw PDF {key} is missing or changed. Run download and preprocess.")
        raw[key] = (report.sha256, report.source_url, report.publication_date.isoformat())
    if raw != {key: (record["sha256"], record["source_url"], record["publication_date"])
               for key, record in manifest["documents"].items()}:
        raise ValueError("The raw corpus changed. Run preprocess, then index.")
    return rows, manifest
