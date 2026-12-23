#!/usr/bin/env python3
"""
Second-pass review of already-redacted drawing PDFs with GPT-4o.

The script only sends text that is visible outside existing redaction regions.
GPT-4o classifies each visible line, a CSV is written for audit/review, and
approved candidates are permanently removed with PyMuPDF redactions.

Examples:
    python second_pass_gpt4o.py drawing_redacted.pdf
    python second_pass_gpt4o.py drawing_redacted.pdf -o output --review-only
    python second_pass_gpt4o.py --dir redacted_drawings -o second_pass_output
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import fitz

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(SCRIPT_DIR / ".env")
except ImportError:
    pass

from redact_drawings.core.geometry import get_existing_redactions_index
from redact_drawings.core.models import PagePlan, lines, tokens
from redact_drawings.core import config
from redact_drawings.core.glossary import protected
from redact_drawings.core.geometry import in_edge_band
from redact_drawings.engine.executor import apply_plan, scrub
from redact_drawings.engine.scanner import scan
from redact_drawings.detection.logos import (
    find_logos,
    learn_logos,
    learn_raster_logos,
    learn_text_marks,
)
from redact_drawings.detection.stamps import find_stamps
from redact_drawings.core.glossary import protected

STOP_TOKENS = {"and", "for", "not", "the", "altered", "ancillary", "approval", "centimeter", "material", "existing", "none", "n/a", "no", "yes", "with"}
SHEET_NUMBER_RX = re.compile(r"^[0-9]*[A-Z]{1,3}[0-9]*[\-.][0-9A-Z.\-]+$", re.IGNORECASE)
DATE_RX = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$")


CSV_COLUMNS = [
    "DECISION",
    "TEXT",
    "PAGE",
    "X0",
    "Y0",
    "X1",
    "Y1",
    "REASON",
    "SOURCE",
]

SYSTEM_PROMPT = """You review visible text from architectural and engineering drawings.

For every item, decide whether the visible text should be permanently redacted.
Return JSON only in this exact shape:
{"verdicts":[{"id":0,"redact":true,"reason":"..."}]}

REDact:
- human names and signatures
- architecture, engineering, construction, owner, tenant, vendor, or consultant organizations
- project names, building names, site identifiers, and proprietary project numbers
- street addresses, cities, states, ZIP/PIN codes, suites, phone numbers, emails, URLs
- copyright ownership and firm attribution
- manufacturer, supplier, representative, contact, and organization values in schedules

KEEP:
- standard architectural, civil, structural, mechanical, and electrical terminology
- generic room names, dimensions, materials, details, notes, schedules, and code references
- drawing titles and abbreviations when they are generic and not identifying a project

When uncertain, redact only when the text is plausibly identifying or confidential.
Return one verdict for every supplied item. Do not invent IDs.
"""


@dataclass
class VisibleCandidate:
    candidate_id: int
    page: int
    text: str
    rect: fitz.Rect
    category: str = ""
    context: str = ""


def _line_candidates(doc: fitz.Document) -> List[VisibleCandidate]:
    """Extract visible text lines while excluding existing redaction regions."""
    candidates: List[VisibleCandidate] = []
    next_id = 0
    for page_number, page in enumerate(doc, 1):
        redactions = get_existing_redactions_index(page)
        for line_text, line_tokens, _ in lines(tokens(page)):
            text = line_text.strip()
            if not text or not line_tokens:
                continue
            visible_tokens = [
                token for token in line_tokens
                if not redactions.is_redacted(token.rect, threshold=0.50)
            ]
            if not visible_tokens:
                continue
            rect = fitz.Rect(visible_tokens[0].rect)
            for token in visible_tokens[1:]:
                rect |= token.rect
            candidates.append(VisibleCandidate(next_id, page_number, text, rect))
            next_id += 1
    return candidates


def _shortlist_candidates(doc: fitz.Document) -> List[VisibleCandidate]:
    """Use local sensitive-content detectors before calling GPT-4o."""
    config.RASTER_EVAL_ENABLED = False
    config.LOGO_TEXT_MARKS = True
    learn_logos(doc)
    learn_raster_logos(doc)
    learn_text_marks(doc)
    detected = scan(doc)
    candidates: List[VisibleCandidate] = []
    next_id = 0
    for candidate in detected:
        c_text = candidate.text.strip()
        if len(c_text) < 3 or c_text.lower() in STOP_TOKENS or protected(c_text) or SHEET_NUMBER_RX.fullmatch(c_text) or DATE_RX.fullmatch(c_text):
            continue
        for page_number in candidate.pages:
            page = doc[page_number - 1]
            redactions = get_existing_redactions_index(page)
            matches = [
                fitz.Rect(rect)
                for rect in page.search_for(candidate.text)
                if not redactions.is_redacted(fitz.Rect(rect), threshold=0.50)
            ]
            for rect in matches:
                candidates.append(
                    VisibleCandidate(
                        candidate_id=next_id,
                        page=page_number,
                        text=candidate.text,
                        rect=rect,
                        category=candidate.cat,
                        context=candidate.ctx,
                    )
                )
                next_id += 1

    for page_number, page in enumerate(doc, 1):
        stats: Dict[str, int] = defaultdict(int)
        redactions = get_existing_redactions_index(page)
        for line_text, line_tokens, _ in lines(tokens(page)):
            text = re.sub(r"\s+", " ", line_text).strip()
            words = re.findall(r"[A-Za-z]{2,}", text)
            if (
                not text
                or not text.isupper()
                or not 2 <= len(words) <= 5
                or len(text) > 80
                or protected(text)
            ):
                continue
            rect = fitz.Rect(line_tokens[0].rect)
            for token in line_tokens[1:]:
                rect |= token.rect
            if not in_edge_band(rect, page) or redactions.is_redacted(rect, threshold=0.50):
                continue
            candidates.append(
                VisibleCandidate(
                    candidate_id=next_id,
                    page=page_number,
                    text=text,
                    rect=rect,
                    category="title_block_name",
                    context="Unlabelled uppercase text in title-block margin",
                )
            )
            next_id += 1

        graphic_regions = list(find_logos(page, stats))
        graphic_regions.extend(find_stamps(page, stats))
        for rect in graphic_regions:
            rect = fitz.Rect(rect)
            if rect.is_empty or redactions.is_redacted(rect, threshold=0.70):
                continue
            candidates.append(
                VisibleCandidate(
                    candidate_id=next_id,
                    page=page_number,
                    text=f"GRAPHIC_REGION p{page_number}",
                    rect=rect,
                    category="logo_or_stamp",
                    context="Detected logo, seal, signature, or stamp artwork",
                )
            )
            next_id += 1
    return candidates


def _chunks(items: Sequence[VisibleCandidate], size: int) -> Iterable[Sequence[VisibleCandidate]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _unique_review_candidates(
    candidates: Sequence[VisibleCandidate],
) -> List[VisibleCandidate]:
    """Review one representative for repeated visible text lines."""
    unique: Dict[str, VisibleCandidate] = {}
    for candidate in candidates:
        key = re.sub(r"\s+", " ", candidate.text).strip().casefold()
        unique.setdefault(key, candidate)
    return list(unique.values())


def _payload(items: Sequence[VisibleCandidate]) -> str:
    return json.dumps(
        [
            {
                "id": item.candidate_id,
                "page": item.page,
                "text": item.text[:500],
                "category": item.category,
                "context": item.context[:200],
            }
            for item in items
        ],
        ensure_ascii=True,
    )


def _parse_verdicts(raw: str) -> Dict[int, Dict[str, object]]:
    text = raw.strip()
    if "```" in text:
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE).strip()
    data = json.loads(text)
    values = data.get("verdicts") if isinstance(data, dict) else data
    if not isinstance(values, list):
        raise ValueError("GPT-4o response did not contain a verdicts list")

    verdicts: Dict[int, Dict[str, object]] = {}
    for value in values:
        if not isinstance(value, dict) or "id" not in value or "redact" not in value:
            continue
        candidate_id = int(value["id"])
        verdicts[candidate_id] = {
            "redact": value["redact"] is True,
            "reason": str(value.get("reason") or ""),
        }
    return verdicts


def review_with_gpt4o(
    candidates: Sequence[VisibleCandidate],
    api_key: str,
    model: str,
    batch_size: int = 80,
) -> tuple[Dict[int, Dict[str, object]], Dict[str, int]]:
    """Review candidates in bounded batches and fail explicitly on API errors."""
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for GPT-4o review.") from exc

    azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    azure_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    azure_deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT") or model
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=azure_version,
            timeout=180.0,
        )
        request_model = azure_deployment
    else:
        client = OpenAI(api_key=api_key, timeout=180.0)
        request_model = model
    all_verdicts: Dict[int, Dict[str, object]] = {}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for batch_number, batch in enumerate(_chunks(candidates, batch_size), 1):
        response = client.chat.completions.create(
            model=request_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Review these visible drawing text lines:\n" + _payload(batch),
                },
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        response_usage = getattr(response, "usage", None)
        if response_usage:
            usage["prompt_tokens"] += int(response_usage.prompt_tokens or 0)
            usage["completion_tokens"] += int(response_usage.completion_tokens or 0)
            usage["total_tokens"] += int(response_usage.total_tokens or 0)
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError(f"GPT-4o returned an empty response for batch {batch_number}.")
        try:
            all_verdicts.update(_parse_verdicts(content))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid GPT-4o JSON response for batch {batch_number}.") from exc
    return all_verdicts, usage


def _write_csv(
    path: Path,
    candidates: Sequence[VisibleCandidate],
    verdicts: Dict[int, Dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for candidate in candidates:
            verdict = verdicts.get(candidate.candidate_id, {})
            decision = "redact" if verdict.get("redact") is True else "keep"
            writer.writerow(
                [
                    decision,
                    candidate.text,
                    candidate.page,
                    round(candidate.rect.x0, 2),
                    round(candidate.rect.y0, 2),
                    round(candidate.rect.x1, 2),
                    round(candidate.rect.y1, 2),
                    verdict.get("reason", "No GPT-4o verdict; kept for safety."),
                    "visible-unredacted-text",
                ]
            )


def _approved_rects(
    doc: fitz.Document,
    candidates: Sequence[VisibleCandidate],
    verdicts: Dict[int, Dict[str, object]],
) -> Dict[int, List[fitz.Rect]]:
    """Use captured visible coordinates for approved candidates."""
    approved: Dict[int, List[fitz.Rect]] = {}
    for candidate in candidates:
        if verdicts.get(candidate.candidate_id, {}).get("redact") is not True:
            continue
        c_clean = candidate.text.strip()
        if len(c_clean) < 3 or c_clean.lower() in STOP_TOKENS or protected(c_clean) or SHEET_NUMBER_RX.fullmatch(c_clean) or DATE_RX.fullmatch(c_clean):
            continue
        page = doc[candidate.page - 1]
        matches = [fitz.Rect(candidate.rect)]
        redactions = get_existing_redactions_index(page)
        visible_matches = [
            rect for rect in matches
            if not redactions.is_redacted(rect, threshold=0.50)
        ]
        if visible_matches:
            approved.setdefault(candidate.page - 1, []).extend(visible_matches)
    return approved


def _sanitize_prefix(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_.") or "drawing"


def _read_review_csv(path: Path) -> tuple[List[VisibleCandidate], Dict[int, Dict[str, object]]]:
    candidates: List[VisibleCandidate] = []
    verdicts: Dict[int, Dict[str, object]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for candidate_id, row in enumerate(csv.DictReader(handle)):
            try:
                page = int(row["PAGE"])
                rect = fitz.Rect(
                    float(row["X0"]), float(row["Y0"]),
                    float(row["X1"]), float(row["Y1"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid candidate CSV row {candidate_id + 2}.") from exc
            candidates.append(VisibleCandidate(
                candidate_id, page, row.get("TEXT", ""), rect,
                row.get("CATEGORY", ""), row.get("CONTEXT", ""),
            ))
            verdicts[candidate_id] = {
                "redact": row.get("DECISION", "").strip().lower() == "redact",
                "reason": row.get("REASON", ""),
            }
    return candidates, verdicts


def process_pdf(
    source: Path,
    output_dir: Path,
    api_key: str,
    model: str,
    review_only: bool,
    batch_size: int,
    review_csv: Optional[Path] = None,
) -> Dict[str, object]:
    start = time.time()
    source = source.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _sanitize_prefix(source)
    csv_path = output_dir / f"{prefix}_second_pass_candidates.csv"
    output_path = output_dir / f"{prefix}_second_pass_redacted.pdf"

    doc = fitz.open(source)
    try:
        if review_csv:
            candidates, verdicts = _read_review_csv(review_csv)
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            print(f"{source.name}: reusing {len(candidates)} CSV decisions.", flush=True)
        else:
            candidates = _shortlist_candidates(doc)
            review_candidates = _unique_review_candidates(candidates)
            print(
                f"{source.name}: found {len(candidates)} visible line(s), "
                f"{len(review_candidates)} unique line(s) for GPT-4o review.",
                flush=True,
            )
            reviewed_verdicts, usage = review_with_gpt4o(
                review_candidates, api_key, model, batch_size
            )
            verdicts = {}
            verdict_by_text = {
                re.sub(r"\s+", " ", candidate.text).strip().casefold(): reviewed_verdicts.get(
                    candidate.candidate_id, {}
                )
                for candidate in review_candidates
            }
            for candidate in candidates:
                verdicts[candidate.candidate_id] = verdict_by_text.get(
                    re.sub(r"\s+", " ", candidate.text).strip().casefold(), {}
                )
        _write_csv(csv_path, candidates, verdicts)

        approved_count = sum(
            1 for candidate in candidates
            if verdicts.get(candidate.candidate_id, {}).get("redact") is True
        )
        if not review_only:
            approved = _approved_rects(doc, candidates, verdicts)
            stats = {"boxes": 0}
            for page_number, rects in approved.items():
                plan = PagePlan(text=rects)
                apply_plan(doc[page_number], plan, stats)
                stats["boxes"] += len(rects)
            scrub(doc, stats)
            doc.save(str(output_path), garbage=4, deflate=True, clean=True)
        else:
            output_path = None
    finally:
        doc.close()

    return {
        "file": source.name,
        "candidates": len(candidates),
        "approved": approved_count,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "cost_usd": round(
            usage["prompt_tokens"] * 2.50 / 1_000_000
            + usage["completion_tokens"] * 10.00 / 1_000_000,
            4,
        ),
        "csv_path": str(csv_path),
        "redacted_path": str(output_path) if output_path else None,
        "time_seconds": round(time.time() - start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-4o second-pass PDF redaction")
    parser.add_argument("input", nargs="?", help="Already-redacted PDF")
    parser.add_argument("--dir", "-d", help="Directory containing already-redacted PDFs")
    parser.add_argument(
        "--output-dir",
        "-o",
        default="./second_pass_output",
        help="Output directory (default: ./second_pass_output)",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o"))
    parser.add_argument(
        "--batch-size",
        type=int,
        default=80,
        help="Visible lines per GPT request (default: 80)",
    )
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="Write the CSV without creating a second redacted PDF",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        help="Reuse an existing review CSV without calling GPT-4o",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("AZURE_OPENAI_API_KEY") or ""
    if not api_key and not args.review_csv:
        parser.error(
            "OPENAI_API_KEY or AZURE_OPENAI_API_KEY is required in the environment or .env file."
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be greater than zero.")

    if args.dir:
        input_dir = Path(args.dir)
        if not input_dir.is_dir():
            parser.error(f"Input directory does not exist: {input_dir}")
        files = sorted(input_dir.glob("*.pdf"))
    elif args.input:
        files = [Path(args.input)]
    else:
        parser.error("Provide an input PDF or --dir.")

    missing = [path for path in files if not path.is_file()]
    if missing:
        parser.error(f"Input PDF does not exist: {missing[0]}")
    if not files:
        parser.error("No PDF files found.")
    if args.review_csv and not args.review_csv.is_file():
        parser.error(f"Review CSV does not exist: {args.review_csv}")

    results = [
        process_pdf(
            source=path,
            output_dir=Path(args.output_dir),
            api_key=api_key,
            model=args.model,
            review_only=args.review_only,
            batch_size=args.batch_size,
            review_csv=args.review_csv,
        )
        for path in files
    ]
    summary_path = Path(args.output_dir) / "second_pass_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
