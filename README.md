# Tesla Financial Report RAG

A Python CLI that searches Tesla shareholder decks and answers questions with PDF-page citations. It combines document text and financial tables with optional chart captions.

## Final benchmark results

The recorded Windows run processed **11 official decks covering 2024 through Q3 2026**, totaling **351 PDF pages, 358 text chunks, and 101 table chunks**. All four configurations ran on the same **22 reviewed questions** with the same 384-dimensional BGE embeddings and a candidate budget of 30.

| Retrieval configuration | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Mean warm latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Text and table dense | 4.5% | 18.2% | 27.3% | 0.103 | 2.7 ms |
| B · Multimodal dense | 4.5% | 18.2% | 27.3% | 0.103 | 2.7 ms |
| C · Dense + BM25 + rank fusion | **18.2%** | 27.3% | **50.0%** | 0.244 | 4.9 ms |
| D · Fusion + cross-encoder | **18.2%** | **36.4%** | 40.9% | **0.258** | 1,105.8 ms |

BM25 fusion improved Recall@10 by **22.7 percentage points** over dense retrieval. The cross-encoder achieved the highest MRR@10 and took **1.11 seconds** per query on average. The **88 retrieval cases** completed without errors.

The run indexed **zero chart captions** and skipped answer generation. A and B therefore searched the same evidence. Chart retrieval gains and generated-answer quality remain unmeasured.

![Recall at ranks 1, 3, 5, and 10 for the four retrieval configurations](results/retrieval_comparison.png)

<details>
<summary>Latency and results by evidence type</summary>

![Mean warm retrieval latency on a logarithmic scale](results/latency_comparison.png)

![Recall at 10 for text and table questions](results/modality_comparison.png)

</details>

[Benchmark report](results/benchmark_report.md) · [CSV](results/evaluation_results.csv) · [Per-question JSON](results/evaluation_results.json)

## Architecture

```mermaid
flowchart TD
    PDF["Official Tesla decks"] --> Parse["PyMuPDF and Unstructured<br/>Page text and financial tables"]
    PDF --> Vision["Optional Gemini vision<br/>Rendered pages to chart captions"]
    Parse --> Evidence["Versioned JSONL<br/>Report, fiscal period, and PDF page"]
    Vision --> Evidence
    Evidence --> Dense["BGE embeddings and Chroma<br/>Text/table and multimodal collections"]
    Evidence --> Sparse["BM25 keyword index"]
    Query["Question and optional report filters"] --> Dense
    Query --> Sparse
    Dense --> DenseAnswer["Baseline or multimodal dense results"]
    Dense --> Fusion["Hybrid search<br/>Reciprocal rank fusion"]
    Sparse --> Fusion
    Fusion --> Rerank["MiniLM cross-encoder"]
    DenseAnswer --> Output["Retrieved evidence or generated answer<br/>with PDF-page citations"]
    Rerank --> Output
```

The app uses **caption-based multimodal RAG**. A vision model describes charts, and retrieval searches their captions alongside text and tables.

## Run locally

Use Python **3.11**. The first run downloads the official PDFs and local model weights. The text-and-table workflow requires no API keys.

```bash
git clone https://github.com/Harsimran-Dalal/Multimodal-RAG-Financial-Document-Analysis.git
cd Multimodal-RAG-Financial-Document-Analysis
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux and macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python main.py setup --text-only
python main.py ask "What did Tesla report for Q3 2026 vehicle deliveries?" --year 2026 --quarter Q3 --category table --retrieve-only
python main.py evaluate --retrieve-only
python -m pytest -q
```

The example query retrieves the operational summary reporting **486,532 deliveries** in Q3 2026. [Tesla Q3 2026 Update, PDF page 5](https://assets-ir.tesla.com/tesla-contents/IR/TSLA-Q3-2026-Update.pdf#page=5)

For chart extraction and generated answers, create a local `.env` and set `GEMINI_API_KEY` and `OPENROUTER_API_KEY`. Then run `python main.py check-config`, `python main.py setup`, and `python main.py chat`. To refresh the corpus, run `python main.py download --update`, `python main.py preprocess`, and `python main.py index`. Report links and release dates come from [Tesla Investor Relations](https://ir.tesla.com/).
