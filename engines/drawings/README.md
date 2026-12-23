# Redact Drawings

Production PDF redaction system specifically engineered for Architectural, Engineering, and Construction (AEC) CAD/BIM drawing sets.

Unlike standard PDF tools that merely draw black boxes over text (leaving underlying glyphs extractable), this tool permanently deletes hidden text, sanitizes vector/raster underlays, detects logos and plot stamps, and preserves background technical line drawings.

---

## Project Hierarchy

```
redact_drawings/
├── README.md                      # Complete system documentation
├── requirements.txt               # Dependencies (pymupdf)
├── pyproject.toml                 # Package setup and metadata
├── main.py                        # Root CLI executable entry point
└── redact_drawings/               # Root Python package
    ├── __init__.py                # Public API exports
    ├── __main__.py                # Package execution entry point (`python -m redact_drawings`)
    ├── cli.py                     # Command-line argument parsing and command dispatch
    │
    ├── core/                      # LAYER 1: Core Domain Primitives
    │   ├── __init__.py
    │   ├── config.py              # Tunables, thresholds, global rules, worker state sync
    │   ├── glossary.py            # Construction dictionary (PROTECTED), dimension guards, normalization
    │   ├── models.py              # Data structures (Tok, Cand, PagePlan, HiddenPlan), reading order
    │   └── geometry.py            # Vector clustering (Disjoint-Set), box merging, aspect guards, text runs
    │
    ├── detection/                 # LAYER 2: Discovery & Detection Engines
    │   ├── __init__.py
    │   ├── detectors.py           # Multi-tier regex patterns (PII, CAD paths, addresses, licenses)
    │   ├── fields.py              # Title-block labeled fields, stamps, slanted quads, map regions
    │   ├── logos.py               # 4-signal logo detection (vector, raster, colour pixel scan, wordmarks)
    │   └── hidden.py              # Paint-order tracking, mask coverage fraction, mask sanitization
    │
    └── engine/                    # LAYER 3: Orchestration & Execution
        ├── __init__.py
        ├── planner.py             # Redaction planning & PagePlan assembly
        ├── executor.py            # Four-pass surgical execution and metadata/attachment scrubbing
        ├── scanner.py             # Candidate discovery and candidates.csv review sheet manager
        ├── verifier.py            # Multi-layer content stream verification, audit, layout stability probe
        └── runner.py              # Single PDF chunking, batch folder processing, multiprocessing workers
```

---

## Architectural Layers

1. **`core/` (Domain Layer)**: Contains no dependencies on outer layers. Manages data contracts (`models.py`), domain rules (`glossary.py`), spatial math (`geometry.py`), and tunables (`config.py`).
2. **`detection/` (Detection Layer)**: Contains specialized discovery engines. Depends only on `core/`.
3. **`engine/` (Processing Layer)**: Coordinates page-level planning, four-pass execution, candidate scanning, multi-layer verification, and worker concurrency.
4. **`cli.py` & `main.py` (Presentation Layer)**: Provides the CLI interface and routes subcommands.

---

## Quick Start (Easiest Method: All-in-One Runner)

```bash
# 1. Install dependencies:
pip install -r requirements.txt

# 2. (Optional) Set up .env with Azure OpenAI credentials for LLM verification:
copy .env.example .env
# Edit .env and paste your API key (if omitted, the system runs purely rule-based)

# 3. Process a single PDF (automatically generates BOTH Candidate.csv and redacted.pdf):
python run_redaction.py "C:\path\to\drawing.pdf" -o "C:\path\to\output" -w 8

# 4. Generate ONLY the Candidate CSV (skip PDF redaction):
python run_redaction.py "C:\path\to\drawing.pdf" --scan-only -o "C:\path\to\output"

# 5. Batch process an entire folder of drawings:
python run_redaction.py --dir "C:\path\to\folder" -o "C:\path\to\output" -w 8

# 6. Run purely deterministic rule-based without an LLM:
python run_redaction.py "C:\path\to\drawing.pdf" --no-llm
```

---

## Detailed Step-by-Step CLI (`main.py`)

```bash
# 1. Scan a drawing set into a review CSV:
python main.py scan "C:\path\drawings.pdf" -o candidates.csv

# 1b. (Optional) Run LLM verification fallback on Low-confidence candidates only:
python main.py llm-verify candidates.csv -o candidates_verified.csv
# Or run scan with automatic LLM verification:
python main.py scan "C:\path\drawings.pdf" -o candidates.csv --llm-verify

# 2. Preview planned redactions non-destructively (colored outlines):
python main.py preview "C:\path\drawings.pdf" -o preview.pdf -r candidates.csv

# 3. Apply real redaction with concurrent page-chunk processing:
python main.py redact "C:\path\drawings.pdf" -o out.pdf -r candidates.csv -j 4 -c 5

# 4. Audit extractable text covered by black/white masks:
python main.py audit "C:\path\drawings.pdf" --show-text

# 5. Batch redact an entire directory of PDFs with multiprocessing:
python main.py batch "C:\drawings_folder" -o "C:\redacted_output" -j 4
```

---

## Programmatic Python API

### File-Based Concurrent Processing
```python
from pathlib import Path
from redact_drawings import run, scan, resolve_terms, verify

pdf_in = Path("drawings.pdf")
pdf_out = Path("redacted_drawings.pdf")

# 1. Resolve terms to redact from auto-detectors + hard-coded rules
terms = resolve_terms(pdf_in, review=None, extra=["Client Name"], auto=True)

# 2. Run surgical four-pass redaction (split into 5-page chunks, 4 parallel workers)
stats = run(pdf_in, pdf_out, terms=terms, preview=False, workers=4, chunk_size=5)

# 3. Verify clean output
exit_code = verify(pdf_out, terms=terms)
assert exit_code == 0
```

### In-Memory Uploaded PDF Processing (Web API / Microservices)
```python
from redact_drawings import process_uploaded_pdf

# Handle uploaded PDF bytes directly (e.g., from FastAPI / Flask / streamlit upload)
stats, redacted_bytes = process_uploaded_pdf(
    uploaded_pdf_bytes,
    terms=["Confidential Project", "Acme Corporation"],
    chunk_size=5,       # Split into 5-page parts
    workers=4,          # Process parts simultaneously on 4 worker processes
    preview=False,
)

# Return redacted_bytes directly in HTTP response
# Or optionally pass output_path="out.pdf" to save to disk directly
```

