"""Run the Tesla financial document assistant from a local Python terminal."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from config import Settings, read_json
from download_data import add_download_args, download, validate_dataset

LOG = logging.getLogger(__name__)
PROVIDERS = ("openrouter", "gemini")
MODES = ("baseline", "multimodal", "hybrid")


def provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--model", help="Model ID for the selected provider")


def preprocess_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--text-only", action="store_true", help="Extract text and tables without paid vision calls")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="Allow an explicitly filtered corpus")
    parser.add_argument("--pdf-backend", choices=("unstructured", "pymupdf"))
    provider_args(parser)


def ask_args(parser: argparse.ArgumentParser) -> None:
    provider_args(parser)
    parser.add_argument("--retrieval-mode", choices=MODES, default="hybrid")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--year", type=int, help="Filter the report's fiscal year")
    parser.add_argument("--quarter", type=str.upper, choices=["Q1", "Q2", "Q3", "Q4"],
                        help="Filter the report's fiscal quarter")
    parser.add_argument("--category", choices=["text", "table", "graph"])
    parser.add_argument("--retrieve-only", action="store_true", help="Print evidence without calling a generation provider")
    parser.add_argument("--json", action="store_true", help="Print the full machine-readable response")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    downloader = commands.add_parser("download", parents=[common], help="Download official Tesla quarterly decks")
    add_download_args(downloader)
    setup = commands.add_parser("setup", parents=[common], help="Download, preprocess, and index")
    add_download_args(setup)
    preprocess_args(setup)
    process = commands.add_parser("preprocess", parents=[common], help="Validate and extract PDF evidence")
    preprocess_args(process)
    index = commands.add_parser("index", parents=[common], help="Build or update the two Chroma collections")
    index.add_argument("--force-rebuild", action="store_true")
    ask = commands.add_parser("ask", parents=[common], help="Answer a question and show its sources")
    ask.add_argument("question")
    ask_args(ask)
    ask_args(commands.add_parser("chat", parents=[common], help="Start an interactive terminal session"))
    generate = commands.add_parser("generate-eval", parents=[common], help="Generate reviewable question candidates")
    provider_args(generate)
    generate.add_argument("--num-questions", type=int, default=100)
    review = commands.add_parser("review-eval", parents=[common], help="Import manually reviewed held-out candidates")
    review.add_argument("--file", type=Path, required=True)
    assess = commands.add_parser("evaluate", parents=[common], help="Compare four retrieval configurations")
    provider_args(assess)
    assess.add_argument("--retrieve-only", action="store_true", help="Run retrieval metrics without generation")
    assess.add_argument("--questions", type=Path)
    assess.add_argument("--judgments", type=Path, help="Optional independent answer-faithfulness judgments")
    stats = commands.add_parser("stats", parents=[common], help="Display validated corpus and index statistics")
    stats.add_argument("--allow-partial", action="store_true")
    check = commands.add_parser("check-config", parents=[common], help="Check model and provider availability")
    provider_args(check)
    check.add_argument("--text-only", action="store_true", help="Skip vision model checks")
    check.add_argument("--offline", action="store_true", help="Report package configuration without contacting APIs")
    return parser


def print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def display(response: dict, *, as_json: bool) -> None:
    if as_json:
        print_json(response)
        return
    print(response["answer"] or "Retrieved evidence")
    for item in response["evidence"]:
        scores = ", ".join(f"{key}={value:.4f}" for key, value in item["scores"].items() if value is not None)
        print(f"\n{item['evidence_id']} {item['citation']} ({item['category']}, {scores})")
        print(f"{item['source_url']}#page={item['page_number']}")
        print(item["text"][:350].replace("\n", " "))


def check_config(settings: Settings, args: argparse.Namespace) -> bool:
    from llm_provider import ProviderError, Providers
    from pdf_processor import package_version

    providers = Providers(settings)
    generation = args.provider or settings.generation_provider
    checks = [(generation, args.model or settings.model(generation, "text"), "text")]
    if settings.generation_fallback and generation != settings.generation_fallback:
        checks.append((settings.generation_fallback, settings.model(settings.generation_fallback, "text"), "text"))
    if not args.text_only:
        checks.append((settings.vision_provider, settings.model(settings.vision_provider, "vision"), "vision"))
        if settings.vision_fallback:
            checks.append((settings.vision_fallback, settings.model(settings.vision_fallback, "vision"), "vision"))
    if settings.embedding_provider != "local":
        checks.append((settings.embedding_provider, settings.model(settings.embedding_provider, "embedding"), "embedding"))
    details = {"embedding_provider": settings.embedding_provider, "local_embedding_model": settings.local_embedding_model,
               "packages": {name: package_version(name) for name in
                            ("sentence-transformers", "torch", "chromadb", "pymupdf", "unstructured",
                             "google-genai", "openai", "rank-bm25")},
               "providers": []}
    for provider, model, task in checks:
        item = {"provider": provider, "model": model, "task": task, "status": "offline; connectivity untested"}
        try:
            if not args.offline:
                providers.validate(provider, model, task, structured=task != "embedding")
                providers.check_access(provider)
                item["status"] = "catalog capability and authentication verified"
        except (ValueError, ProviderError) as exc:
            item["status"] = "unavailable"
            item["error"] = str(exc)
        details["providers"].append(item)
    print_json(details)
    return not any(item["status"] == "unavailable" for item in details["providers"])


def run(args: argparse.Namespace) -> int:
    options = {}
    if args.command in {"preprocess", "setup"}:
        for name in ("provider", "model", "pdf_backend"):
            if getattr(args, name) is None:
                continue
            if name == "provider":
                options["vision_provider"] = args.provider
            elif name == "pdf_backend":
                options[name] = args.pdf_backend
        if args.model:
            active = args.provider or Settings.load().vision_provider
            options[f"{active}_vision_model"] = args.model
    settings = Settings.load(**options)
    command = args.command
    if command in {"setup", "download"}:
        reports = download(settings, year=args.year, quarter=args.quarter, update=args.update, force=args.force)
        print_json({"validated_manifest_documents": len(reports), "manifest": "data/raw/manifest.json"})
    if command in {"setup", "preprocess"}:
        from pdf_processor import preprocess

        processed = preprocess(settings, text_only=args.text_only, force=args.force_rebuild,
                               require_all=not args.allow_partial)
        print_json({"documents": len(processed["documents"]), "pages": processed["pages"],
                    "counts": processed["counts"], "failed_vision_pages": processed["failed_vision_pages"]})
        if processed["failed_vision_pages"]:
            LOG.warning("Failed vision pages can be resumed with preprocess. Successful pages are already cached.")
            return 1
    if command in {"setup", "index"}:
        from vector_store import build_index

        print_json(build_index(settings, force=args.force_rebuild))
    if command in {"ask", "chat"}:
        from rag_pipeline import Pipeline
        from vector_store import Filters

        pipeline = Pipeline(settings)
        filters = Filters(year=args.year, quarter=args.quarter, category=args.category)
        def answer(question: str) -> None:
            response = pipeline.ask(question, mode=args.retrieval_mode, top_k=args.top_k, filters=filters,
                                    provider=args.provider, model=args.model, retrieve_only=args.retrieve_only)
            display(response, as_json=args.json)

        if command == "ask":
            answer(args.question)
        else:
            from llm_provider import ProviderError

            print("Tesla financial reports. Type exit to quit.")
            while True:
                try:
                    question = input("\nQuestion> ").strip()
                except EOFError:
                    break
                if question.casefold() in {"exit", "quit"}:
                    break
                if question:
                    try:
                        answer(question)
                    except (ValueError, ProviderError) as exc:
                        LOG.error("%s", exc)
    if command == "stats":
        reports = validate_dataset(settings, require_all=not args.allow_partial)
        dataset = {"document_count": len(reports), "page_count": sum(report.page_count for report in reports),
                   "by_year": {year: {"documents": sum(r.year == year for r in reports),
                                      "pages": sum(r.page_count for r in reports if r.year == year)}
                               for year in sorted({r.year for r in reports})}}
        for label, path in (("processed", settings.processed / "manifest.json"),
                            ("index", settings.storage / "index_manifest.json")):
            if path.is_file():
                dataset[label] = read_json(path)
        if "processed" in dataset:
            hashes = {r.document_id: r.sha256 for r in reports}
            dataset["processed_current"] = hashes == {
                key: record["sha256"] for key, record in dataset["processed"]["documents"].items()}
        if "index" in dataset:
            from embeddings import Embedder

            dataset["index_current"] = bool(dataset.get("processed_current")) and not (
                settings.storage / "index_pending").exists() and (
                    dataset["index"]["dataset_hash"] == dataset["processed"]["elements_sha256"] and
                    dataset["index"]["embedding_id"] == Embedder(settings).identity)
        print_json(dataset)
    if command == "generate-eval":
        from evaluation import generate_questions

        print_json(generate_questions(settings, args.num_questions, provider=args.provider, model=args.model))
    if command == "review-eval":
        from evaluation import import_review

        print_json({"approved": import_review(settings, args.file)})
    if command == "evaluate":
        from evaluation import benchmark

        result = benchmark(settings, retrieve_only=args.retrieve_only, questions_path=args.questions,
                           provider=args.provider, model=args.model, judgments_path=args.judgments)
        print_json({"questions": result["questions"], "results": "results/benchmark_report.md",
                    "failures": sum("error" in case for case in result["cases"])})
        return int(any("error" in case for case in result["cases"]))
    if command == "check-config":
        return 0 if check_config(settings, args) else 1
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = make_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    # HTTP client debug tracing can include credentials and full payloads.
    for name in ("httpx", "httpcore", "openai", "google_genai", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
    from llm_provider import ProviderError

    try:
        return run(args)
    except KeyboardInterrupt:
        LOG.warning("Interrupted. Saved download and vision caches can be reused.")
        return 130
    except (ValueError, OSError, ImportError, ProviderError) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
