#!/usr/bin/env python3
"""Use GPT-4o vision to find tight sensitive regions in drawing title blocks."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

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
from redact_drawings.engine.executor import scrub

GRID_STEP = 100
PAGE_BATCH_SIZE = 6
MAX_RENDER_PIXELS = 1_000_000
MIN_RECT_SIZE = 2.0
MAX_RECT_WIDTH_FRACTION = 0.60
MAX_RECT_HEIGHT_FRACTION = 0.20
CSV_COLUMNS = ["DECISION", "PAGE", "X0", "Y0", "X1", "Y1", "TEXT", "REASON", "SOURCE"]

SYSTEM_PROMPT = """You identify confidential or personally identifying content in architectural drawing title blocks.
The image crops are already limited to likely title-block areas. Return JSON only:
{"items":[{"page":1,"kind":"region","x0":0,"y0":0,"x1":0,"y1":0,"reason":"..."}]}

Redact:
- human names, signatures, professional seals, stamps, and initials
- company, consultant, architect, engineer, contractor, owner, vendor, or client names
- project/building/site names, addresses, cities, ZIP codes, phones, emails, URLs
- logos or marks that identify a company, project, owner, or professional
- proprietary project numbers and copyright/firm attribution

Keep:
- all generic technical drawing text, dimensions, room names, materials, code references,
  sheet numbers, revision numbers, dates, scales, and standard abbreviations
- title-block labels when they are not identifying

Coordinates are PDF points relative to the top-left of that crop, not image pixels.
Do not return a large title block or table region. Return only tight boxes around the
specific sensitive item. Do not redact generic labels such as OWNER, PROJECT, ADDRESS,
CITY, STATE, PHONE, DATE, SHEET, TITLE, SCALE, DRAWN, CHECKED, APPROVED, or ISSUE.
Do not redact standalone dates, city/state names, technical words, dimensions, or
standard abbreviations. If uncertain, keep it. Return no more than 20 boxes per page.
"""


@dataclass
class Crop:
    page: int
    rect: fitz.Rect
    image: str
    texts: list[dict[str, Any]]


def _edge_rect(page: fitz.Page) -> fitz.Rect:
    box = page.mediabox
    words = page.get_text("words")
    labels = {
        "project", "project name", "project number", "sheet", "sheet number",
        "title", "drawn", "checked", "approved", "scale", "address", "owner",
        "architect", "consultant", "engineer", "contractor", "revision",
        "copyright", "issued", "issue", "file information",
    }
    scores = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    regions = {
        "left": fitz.Rect(box.x0, box.y0, box.x0 + box.width * .28, box.y1),
        "right": fitz.Rect(box.x1 - box.width * .28, box.y0, box.x1, box.y1),
        "top": fitz.Rect(box.x0, box.y0, box.x1, box.y0 + box.height * .28),
        "bottom": fitz.Rect(box.x0, box.y1 - box.height * .28, box.x1, box.y1),
    }
    for word in words:
        text = re.sub(r"\s+", " ", word[4]).strip().casefold()
        if text in labels:
            for edge, region in regions.items():
                if not (fitz.Rect(word[:4]) & region).is_empty:
                    scores[edge] += 1
    edge = max(scores, key=scores.get)
    if scores[edge] == 0:
        edge = "bottom" if page.rotation in (90, 270) else "right"
    return regions[edge]


def _crop_rect(page: fitz.Page) -> fitz.Rect:
    rect = _edge_rect(page)
    # Keep a little context, but never send the whole page.
    box = page.mediabox
    if rect.x0 > box.x0:
        rect.x0 = max(box.x0, rect.x0 - 20)
    if rect.y0 > box.y0:
        rect.y0 = max(box.y0, rect.y0 - 20)
    if rect.x1 < box.x1:
        rect.x1 = min(box.x1, rect.x1 + 20)
    if rect.y1 < box.y1:
        rect.y1 = min(box.y1, rect.y1 + 20)
    return rect


def _render_crop(page: fitz.Page, rect: fitz.Rect) -> str:
    scale = min(1.35, (MAX_RENDER_PIXELS / max(rect.width * rect.height, 1)) ** 0.5)
    pix = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        clip=rect,
        alpha=False,
    )
    buffer = io.BytesIO(pix.tobytes("png"))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _text_items(page: fitz.Page, crop: fitz.Rect) -> list[dict[str, Any]]:
    redactions = get_existing_redactions_index(page)
    items = []
    for text_id, word in enumerate(page.get_text("words")):
        word_rect = fitz.Rect(word[:4])
        if word_rect & crop and not redactions.is_redacted(word_rect, threshold=.5):
            items.append({
                "id": text_id,
                "text": word[4],
                "x0": round(word_rect.x0 - crop.x0, 1),
                "y0": round(word_rect.y0 - crop.y0, 1),
                "x1": round(word_rect.x1 - crop.x0, 1),
                "y1": round(word_rect.y1 - crop.y0, 1),
            })
    return items


def _build_crops(doc: fitz.Document) -> list[Crop]:
    crops = []
    for page_number, page in enumerate(doc, 1):
        rect = _crop_rect(page)
        crops.append(Crop(page_number, rect, _render_crop(page, rect), _text_items(page, rect)))
    return crops


def _chunks(items: list[Crop], size: int) -> Iterable[list[Crop]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _parse_json(content: str) -> list[dict[str, Any]]:
    parsed = json.loads(content)
    items = parsed.get("items", []) if isinstance(parsed, dict) else []
    return [item for item in items if isinstance(item, dict)]


def _review_batch(client: Any, model: str, crops: list[Crop]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    blocks = []
    content: list[dict[str, Any]] = [{"type": "text", "text": (
        "Review these labeled title-block crops. Text coordinates are relative to each crop.\n\n"
    )}]
    for crop in crops:
        blocks.append(
            f"PAGE {crop.page}: crop origin=({crop.rect.x0:.1f},{crop.rect.y0:.1f}), "
            f"crop size=({crop.rect.width:.1f},{crop.rect.height:.1f}). "
            "Return boxes in these crop coordinates."
        )
        content.append({"type": "text", "text": blocks[-1]})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{crop.image}", "detail": "low"},
        })
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_completion_tokens=1200,
    )
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    response_usage = getattr(response, "usage", None)
    if response_usage:
        usage = {
            "prompt_tokens": int(response_usage.prompt_tokens or 0),
            "completion_tokens": int(response_usage.completion_tokens or 0),
            "total_tokens": int(response_usage.total_tokens or 0),
        }
    message = response.choices[0].message.content
    if not message:
        raise RuntimeError("GPT-4o returned an empty vision response.")
    return _parse_json(message), usage


def _client(api_key: str, model: str) -> tuple[Any, str]:
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the openai package before running this script.") from exc
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        return AzureOpenAI(
            api_key=api_key,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            timeout=180.0,
        ), os.environ.get("AZURE_OPENAI_DEPLOYMENT") or model
    return OpenAI(api_key=api_key, timeout=180.0), model


def _normalise_items(items: list[dict[str, Any]], crops: list[Crop]) -> list[dict[str, Any]]:
    by_page = {crop.page: crop for crop in crops}
    output = []
    for item in items:
        try:
            page_number = int(item["page"])
            crop = by_page[page_number]
            x0, y0 = float(item["x0"]), float(item["y0"])
            x1, y1 = float(item["x1"]), float(item["y1"])
        except (KeyError, TypeError, ValueError):
            continue
        if item.get("kind") == "text":
            text_id = item.get("text_id")
            text = next((v["text"] for v in crop.texts if v["id"] == text_id), "")
            if not text:
                continue
            matches = [v for v in crop.texts if v["id"] == text_id]
            x0, y0, x1, y1 = matches[0]["x0"], matches[0]["y0"], matches[0]["x1"], matches[0]["y1"]
        rect = fitz.Rect(
            crop.rect.x0 + x0, crop.rect.y0 + y0,
            crop.rect.x0 + x1, crop.rect.y0 + y1,
        )
        if rect.width < MIN_RECT_SIZE or rect.height < MIN_RECT_SIZE:
            continue
        # The crop is already inside the page media box, so clipping against
        # it keeps model coordinates valid without confusing crop metadata
        # with a PyMuPDF page object.
        rect &= crop.rect
        if rect.is_empty:
            continue
        if (
            rect.width > crop.rect.width * MAX_RECT_WIDTH_FRACTION
            or rect.height > crop.rect.height * MAX_RECT_HEIGHT_FRACTION
        ):
            continue
        output.append({
            "page": page_number,
            "rect": rect,
            "text": text if item.get("kind") == "text" else f"[{item.get('kind', 'region')}]",
            "reason": str(item.get("reason", "")),
        })
    unique = {}
    for item in output:
        key = (item["page"], tuple(round(v, 1) for v in item["rect"]))
        unique[key] = item
    return list(unique.values())


def process_pdf(
    source: Path,
    output_dir: Path,
    api_key: str,
    model: str,
    review_only: bool,
    max_pages: int | None = None,
) -> dict[str, Any]:
    start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem).strip("_.") or "drawing"
    output = output_dir / f"{prefix}_llm_redacted.pdf"
    csv_path = output_dir / f"{prefix}_llm_regions.csv"
    client, request_model = _client(api_key, model)
    doc = fitz.open(source)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    try:
        crops = _build_crops(doc)
        if max_pages is not None:
            crops = crops[:max_pages]
        raw_items = []
        for batch in _chunks(crops, PAGE_BATCH_SIZE):
            items, batch_usage = _review_batch(client, request_model, batch)
            raw_items.extend(items)
            for key in usage:
                usage[key] += batch_usage[key]
        regions = _normalise_items(raw_items, crops)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
            for item in regions:
                rect = item["rect"]
                writer.writerow([
                    "redact", item["page"], round(rect.x0, 2), round(rect.y0, 2),
                    round(rect.x1, 2), round(rect.y1, 2), item["text"], item["reason"], "gpt4o-vision",
                ])
        if not review_only:
            for item in regions:
                doc[item["page"] - 1].add_redact_annot(
                    item["rect"], fill=(0, 0, 0), cross_out=False
                )
            for page in doc:
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_REMOVE,
                    graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                    text=fitz.PDF_REDACT_TEXT_REMOVE,
                )
            stats: dict[str, int] = {}
            scrub(doc, stats)
            doc.save(str(output), garbage=4, deflate=True, clean=True)
        return {
            "file": source.name,
            "pages": doc.page_count,
            "regions": len(regions),
            "output": str(output) if not review_only else None,
            "csv": str(csv_path),
            "review_only": review_only,
            "usage": usage,
            "time_seconds": round(time.time() - start, 1),
        }
    finally:
        doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-4o vision redaction for drawing title blocks")
    parser.add_argument("input", type=Path, help="PDF file or directory of PDFs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o"))
    parser.add_argument("--review-only", action="store_true", help="Write CSV without applying redactions")
    parser.add_argument("--max-pages", type=int, help="Process only the first N pages for a safe test")
    args = parser.parse_args()
    api_key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set AZURE_OPENAI_API_KEY or OPENAI_API_KEY in .env.")
    sources = [args.input] if args.input.is_file() else sorted(args.input.glob("*.pdf"))
    if not sources:
        parser.error("No PDF files found.")
    summaries = []
    for source in sources:
        print(f"Processing {source.name}...", flush=True)
        summaries.append(process_pdf(
            source, args.output, api_key, args.model, args.review_only, args.max_pages
        ))
        print(json.dumps(summaries[-1], indent=2), flush=True)
    (args.output / "llm_region_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
