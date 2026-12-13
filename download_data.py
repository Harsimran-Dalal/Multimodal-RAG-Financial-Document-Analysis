"""Discover, download, and validate official Tesla shareholder decks."""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from filelock import FileLock
from pydantic import BaseModel, Field

from config import Quarter, Settings, atomic_bytes, file_digest, now, read_json, save_json

LOG = logging.getLogger(__name__)
ARCHIVES = ("https://ir.tesla.com/?FilingId=775920", "https://ir.tesla.com/")
HOSTS = {"ir.tesla.com", "digitalassets.tesla.com", "assets-ir.tesla.com", "www.tesla.com", "tesla.com"}
CDN = "https://digitalassets.tesla.com/tesla-contents/image/upload/"
ASSETS = "https://assets-ir.tesla.com/tesla-contents/IR/"
MONTHS = {name: month for month, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
# Links and dates transcribed from the shareholder deck column on Tesla IR.
FALLBACK = {
    (2024, "Q1"): ("2024-04-23", CDN + "IR/TSLA-Q1-2024-Update.pdf"),
    (2024, "Q2"): ("2024-07-23", CDN + "IR/TSLA-Q2-2024-Update.pdf"),
    (2024, "Q3"): ("2024-10-23", CDN + "IR/TSLA-Q3-2024-Update.pdf"),
    (2024, "Q4"): ("2025-01-29", CDN + "IR/TSLA-Q4-2024-Update.pdf"),
    (2025, "Q1"): ("2025-04-22", CDN + "IR/IR/TSLA-Q1-2025-Update.pdf"),
    (2025, "Q2"): ("2025-07-23", "https://www.tesla.com/sites/default/files/downloads/TSLA-Q2-2025-Update.pdf"),
    (2025, "Q3"): ("2025-10-22", ASSETS + "TSLA-Q3-2025-Update.pdf"),
    (2025, "Q4"): ("2026-01-28", ASSETS + "TSLA-Q4-2025-Update.pdf"),
    (2026, "Q1"): ("2026-04-22", ASSETS + "TSLA-Q1-2026-Update.pdf"),
    (2026, "Q2"): ("2026-07-22", ASSETS + "TSLA-Q2-2026-Update.pdf"),
    (2026, "Q3"): ("2026-10-21", ASSETS + "TSLA-Q3-2026-Update.pdf"),
}


class Report(BaseModel):
    """On-disk metadata for one verified PDF."""

    document_id: str
    company: Literal["Tesla"] = "Tesla"
    year: int
    quarter: Quarter
    publication_date: date
    source_url: str
    local_path: str
    page_count: int = Field(gt=0)
    file_size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    download_timestamp: datetime
    validation_status: Literal["valid"] = "valid"
    etag: str | None = None
    last_modified: str | None = None


def report_id(year: int, quarter: str) -> str:
    return f"tesla-{year}-{quarter.lower()}"


def filename(year: int, quarter: str) -> str:
    return f"TSLA-{quarter}-{year}-Update.pdf"


def official_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.hostname in HOSTS and parsed.username is None


def discover(html: str, base: str) -> dict[tuple[int, str], tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    found = {}
    for table in soup.find_all("table"):
        headers = [cell.get_text(" ", strip=True).lower() for cell in table.select("tr th")]
        if not {"shareholder deck", "earnings date", "quarter"} <= set(headers):
            continue
        year = None
        for row in table.select("tr"):
            cells = row.find_all(["th", "td"], recursive=False)
            labels = [cell.get_text(" ", strip=True) for cell in cells]
            quarter_index = next((i for i, label in enumerate(labels) if re.fullmatch(r"Q[1-4]", label)), None)
            if quarter_index is None:
                continue
            years = [int(label) for label in labels[:quarter_index] if re.fullmatch(r"20\d{2}", label)]
            if years:
                year = years[-1]
            quarter = labels[quarter_index]
            deck_index = quarter_index + headers.index("shareholder deck") - headers.index("quarter")
            date_index = quarter_index + headers.index("earnings date") - headers.index("quarter")
            if not year or deck_index >= len(cells) or date_index >= len(cells):
                continue
            match = re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2}),\s+(20\d{2})", labels[date_index])
            if not match:
                continue
            try:
                month, day, publication_year = match.groups()
                published = date(int(publication_year), MONTHS[month[:3].lower()], int(day))
            except (ValueError, KeyError):
                continue
            for link in cells[deck_index].find_all("a", href=True):
                url = urljoin(base, link["href"])
                if official_url(url):
                    found[(year, quarter)] = (published.isoformat(), url)
                    break
    return found


def fetch(url: str, settings: Settings, *, expect_pdf: bool = False,
          conditional: dict[str, str] | None = None,
          fiscal_period: tuple[int, str] | None = None) -> requests.Response:
    for attempt in range(settings.max_retries + 1):
        try:
            # Follow redirects explicitly so no request leaves the official host allowlist.
            target = url
            for _ in range(10):
                if not official_url(target):
                    raise ValueError(f"Unexpected Tesla download host: {urlsplit(target).hostname}")
                response = requests.get(target, timeout=settings.request_timeout, allow_redirects=False,
                                        headers={"User-Agent": "Mozilla/5.0 TeslaDeckResearch/1.0",
                                                 **(conditional or {})})
                if not response.is_redirect:
                    break
                target = urljoin(target, response.headers["Location"])
            else:
                raise ValueError("Tesla URL redirected too many times")
            response.raise_for_status()
            if response.status_code == 304 and conditional:
                return response
            try:
                if expect_pdf and not response.content.startswith(b"%PDF-"):
                    raise ValueError("Response lacks a PDF signature")
                if fiscal_period:
                    pdf_metadata(response.content, *fiscal_period)
            except ValueError:
                if attempt == settings.max_retries:
                    raise
            else:
                return response
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if (status not in {408, 429} and status < 500) or attempt == settings.max_retries:
                raise
        except (requests.ConnectionError, requests.Timeout):
            if attempt == settings.max_retries:
                raise
        time.sleep(min(2 ** attempt, 20))
    raise AssertionError("Retry loop exhausted")


def pdf_metadata(content: bytes, year: int, quarter: str) -> int:
    """Validate signature, document readability, and the actual cover period."""
    import pymupdf

    if not content.startswith(b"%PDF-"):
        raise ValueError("Missing PDF signature")
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.is_encrypted or document.is_repaired or not document.page_count:
                raise ValueError("PDF is encrypted, damaged, or empty")
            cover = " ".join(document[0].get_text().split())
            if not re.search(rf"\b{quarter}\s*(?:and\s+FY\s+)?[-–]?\s*{year}\s+(?:Update|Quarterly)", cover, re.I):
                raise ValueError(f"Cover does not identify {quarter} {year}")
            for page in document:
                page.get_text()
            return document.page_count
    except (RuntimeError, pymupdf.FileDataError) as exc:
        raise ValueError("Unreadable PDF") from exc


def load_manifest(settings: Settings) -> dict[str, Report]:
    path = settings.raw / "manifest.json"
    if not path.exists():
        return {}
    records = [Report.model_validate(row) for row in read_json(path)["documents"]]
    result = {report.document_id: report for report in records}
    if len(result) != len(records):
        raise ValueError("Duplicate document IDs in raw manifest")
    return result


def download(settings: Settings, *, year: int | None = None, quarter: str | None = None,
             update: bool = False, force: bool = False) -> list[Report]:
    settings.create_dirs()
    with FileLock(str(settings.raw / "download.lock"), timeout=30):
        return _download(settings, year=year, quarter=quarter, update=update, force=force)


def valid_cached_pdf(path: Path, report: Report | None) -> bool:
    if report is None or not path.is_file():
        return False
    try:
        return (path.stat().st_size == report.file_size and file_digest(path) == report.sha256
                and pdf_metadata(path.read_bytes(), report.year, report.quarter) == report.page_count)
    except (OSError, ValueError):
        return False


def _download(settings: Settings, *, year: int | None, quarter: str | None, update: bool, force: bool) -> list[Report]:
    reports = load_manifest(settings)
    requested = {p for p in FALLBACK if (year is None or p[0] == year) and (quarter is None or p[1] == quarter)}
    if not update and not requested:
        raise ValueError("No published decks match the requested filters. Use --update to discover new quarters.")
    if not update and not force and all(
            valid_cached_pdf(settings.raw / str(y) / filename(y, q), reports.get(report_id(y, q)))
            for y, q in requested):
        LOG.info("Verified %d requested cached PDFs", len(requested))
        return list(reports.values())
    discovered = {}
    for url in ARCHIVES:
        try:
            response = fetch(url, settings)
            discovered.update(discover(response.text, response.url or url))
            if FALLBACK.keys() <= discovered.keys():
                break
        except (requests.RequestException, ValueError) as exc:
            LOG.warning("Tesla archive unavailable (%s). Using verified deck links where needed.", exc)
    if not discovered:
        LOG.warning("Quarterly disclosure table unavailable. Using verified deck links.")
    periods = requested
    if update:
        periods.update(period for period, (published, _) in discovered.items()
                       if period > max(FALLBACK) and date.fromisoformat(published) <= date.today())
    periods = sorted(p for p in periods if (year is None or p[0] == year) and (quarter is None or p[1] == quarter))
    if not periods:
        raise ValueError("No published decks match the requested filters")
    seen = {report.sha256: key for key, report in reports.items()}
    failures = []

    def checkpoint() -> None:
        save_json(settings.raw / "manifest.json", {"documents": [report.model_dump(mode="json")
                                                                 for _, report in sorted(reports.items())],
                                                  "failures": failures})

    for count, (fiscal_year, fiscal_quarter) in enumerate(periods, 1):
        key = report_id(fiscal_year, fiscal_quarter)
        path = settings.raw / str(fiscal_year) / filename(fiscal_year, fiscal_quarter)
        previous = reports.get(key)
        sources = list(dict.fromkeys(source for source in
                       (discovered.get((fiscal_year, fiscal_quarter)), FALLBACK.get((fiscal_year, fiscal_quarter)))
                       if source))
        LOG.info("[%d/%d] %s", count, len(periods), key)
        valid_local = not force and valid_cached_pdf(path, previous)
        if valid_local and not update:
            LOG.info("Verified cached file %s", path.name)
            continue
        if not valid_local and not force and path.exists():
            LOG.warning("Refreshing invalid or unregistered local file %s", path.name)
        last_error = None
        for published, url in sources:
            try:
                conditional = {}
                if valid_local and previous.source_url == url:
                    if previous.etag:
                        conditional["If-None-Match"] = previous.etag
                    if previous.last_modified:
                        conditional["If-Modified-Since"] = previous.last_modified
                response = fetch(url, settings, expect_pdf=True, conditional=conditional,
                                 fiscal_period=(fiscal_year, fiscal_quarter))
                if response.status_code == 304:
                    reports[key] = previous.model_copy(update={"publication_date": date.fromisoformat(published)})
                    checkpoint()
                    LOG.info("Tesla confirmed %s is unchanged", path.name)
                    break
                content = response.content
                pages = pdf_metadata(content, fiscal_year, fiscal_quarter)
                checksum = hashlib.sha256(content).hexdigest()
                if checksum in seen and seen[checksum] != key:
                    raise ValueError(f"Duplicate of {seen[checksum]}")
                report = Report(document_id=key, year=fiscal_year, quarter=fiscal_quarter,
                                publication_date=published, source_url=url, local_path=path.relative_to(settings.raw).as_posix(),
                                page_count=pages, file_size=len(content), sha256=checksum,
                                download_timestamp=previous.download_timestamp if valid_local and previous.sha256 == checksum else now(),
                                etag=response.headers.get("ETag"), last_modified=response.headers.get("Last-Modified"))
                if not valid_local or previous.sha256 != checksum:
                    atomic_bytes(path, content)
                if previous and previous.sha256 != checksum:
                    seen.pop(previous.sha256, None)
                reports[key] = report
                seen[checksum] = key
                checkpoint()
                LOG.info("Validated %s (%d pages)", key, pages)
                break
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                LOG.warning("%s failed at %s: %s", key, url, exc)
        else:
            failures.append(f"{key}: {last_error}")
    checkpoint()
    if failures:
        raise ValueError("Failed deck downloads:\n" + "\n".join(failures))
    return list(reports.values())


def validate_dataset(settings: Settings, *, require_all: bool = True) -> list[Report]:
    """Walk the raw directory, verify identity/checksums, and detect duplicates."""
    manifest = load_manifest(settings)
    paths = {path.relative_to(settings.raw).as_posix(): path for path in settings.raw.rglob("*.pdf")}
    if len({report.local_path for report in manifest.values()}) != len(manifest):
        raise ValueError("Duplicate local paths in raw manifest")
    problems = [f"Unregistered PDF {path}" for path in sorted(paths.keys() - {r.local_path for r in manifest.values()})]
    valid = {}
    checksums = {}
    for key, report in sorted(manifest.items()):
        try:
            path = paths.get(report.local_path)
            if path is None:
                raise ValueError("missing PDF")
            if key != report_id(report.year, report.quarter) or path.name != filename(report.year, report.quarter):
                raise ValueError("manifest identity does not match file")
            if not official_url(report.source_url):
                raise ValueError("source URL is not on an official host")
            if file_digest(path) != report.sha256 or path.stat().st_size != report.file_size:
                raise ValueError("file checksum or size changed")
            if pdf_metadata(path.read_bytes(), report.year, report.quarter) != report.page_count:
                raise ValueError("PDF page count changed")
            if report.sha256 in checksums:
                raise ValueError(f"duplicate of {checksums[report.sha256]}")
            checksums[report.sha256] = key
            valid[key] = report
        except ValueError as exc:
            problems.append(f"{key}: {exc}")
    expected = {report_id(*period) for period in FALLBACK}
    missing = sorted(expected - valid.keys())
    if missing and require_all:
        problems.append("Missing required reports: " + ", ".join(missing))
    if problems or not valid:
        raise ValueError("Dataset validation failed:\n" + "\n".join(problems or ["No verified decks. Run download first."]))
    LOG.info("Validated dataset: %d PDFs, %d pages", len(valid), sum(r.page_count for r in valid.values()))
    for year, count in sorted(Counter(r.year for r in valid.values()).items()):
        LOG.info("%d: %d PDFs, %d pages", year, count, sum(r.page_count for r in valid.values() if r.year == year))
    return list(valid.values())


def add_download_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--year", type=int)
    parser.add_argument("--quarter", type=str.upper, choices=["Q1", "Q2", "Q3", "Q4"])
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--force", action="store_true")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_download_args(parser)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        download(Settings.load(), **vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
