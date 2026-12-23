#!/usr/bin/env python3
"""Fast geometric redaction for drawing title blocks and strong sensitive text."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import fitz

from redact_drawings.core import config
from redact_drawings.core.models import lines, span_tokens, tokens
from redact_drawings.core.geometry import get_existing_redactions_index, is_already_redacted
from redact_drawings.detection.detectors import DETECTORS
from redact_drawings.detection.consultants import find_consultant_blocks
from redact_drawings.detection.fields import find_labeled_field_values, find_stamp_orgs
from redact_drawings.detection.logos import find_logos, learn_logos, learn_raster_logos
from redact_drawings.detection.stamps import find_stamps
from redact_drawings.detection.tables import find_sensitive_table_cells
from redact_drawings.core.glossary import protected
from redact_drawings.engine.executor import scrub


EDGE_FRACTION = 0.24
TITLE_LABELS = {
    "project", "project name", "project number", "sheet", "sheet number",
    "sheet name", "title", "drawn", "checked", "approved", "date", "scale",
    "address", "city", "state", "zip", "owner", "architect", "consultant",
    "engineer", "contractor", "revision", "revisions", "seal", "stamp",
    "file information", "copyright", "issued", "issue",
}


def _edge_rect(page: fitz.Page, edge: str) -> fitz.Rect:
    w, h = page.mediabox.width, page.mediabox.height
    if edge == "left":
        return fitz.Rect(0, 0, w * EDGE_FRACTION, h)
    if edge == "right":
        return fitz.Rect(w * (1 - EDGE_FRACTION), 0, w, h)
    if edge == "top":
        return fitz.Rect(0, 0, w, h * EDGE_FRACTION)
    return fitz.Rect(0, h * (1 - EDGE_FRACTION), w, h)


def _label_score(page: fitz.Page, edge: str) -> int:
    region = _edge_rect(page, edge)
    score = 0
    for word in page.get_text("words"):
        text = re.sub(r"\s+", " ", word[4]).strip().casefold()
        if (fitz.Rect(word[:4]) & region).is_empty:
            continue
        if text in TITLE_LABELS:
            score += 3
        elif any(text.startswith(label + ":") for label in TITLE_LABELS):
            score += 2
    return score


def titleblock_edge(page: fitz.Page) -> Tuple[str, fitz.Rect]:
    """Choose the page edge containing the densest title-block labels."""
    scores = {edge: _label_score(page, edge) for edge in ("left", "right", "top", "bottom")}
    best_edge = max(scores, key=scores.get)
    if scores[best_edge] == 0:
        best_edge = "bottom" if page.rotation in (90, 270) else "right"
    return best_edge, _edge_rect(page, best_edge)


def titleblock_regions(page: fitz.Page) -> List[Tuple[str, fitz.Rect]]:
    scores = {edge: _label_score(page, edge) for edge in ("left", "right", "top", "bottom")}
    best_edge, best_region = titleblock_edge(page)
    if not any(scores.values()):
        return [(best_edge, best_region)]
    threshold = max(scores.values()) * 0.65
    regions = [
        (edge, _edge_rect(page, edge))
        for edge, score in scores.items()
        if score >= 10 and score >= threshold
    ]
    return regions or [(best_edge, best_region)]


def _strong_detector_rects(page: fitz.Page) -> List[fitz.Rect]:
    """Find strong regex matches without covering surrounding title-block art."""
    found: List[fitz.Rect] = []
    for line_text, line_tokens, spans in lines(tokens(page)):
        if not line_text.strip():
            continue
        for _category, confidence, regex in DETECTORS:
            if confidence != "high":
                continue
            for match in regex.finditer(line_text):
                start = match.start(1) if match.lastindex and match.group(1) else match.start()
                end = match.end(1) if match.lastindex and match.group(1) else match.end()
                matched = span_tokens((start, end), line_tokens, spans)
                if not matched:
                    continue
                rect = fitz.Rect(matched[0].rect)
                for token in matched[1:]:
                    rect |= token.rect
                found.append(rect)
    return found


def _precise_rects(page: fitz.Page, title_rects: List[fitz.Rect]) -> List[fitz.Rect]:
    """Collect only sensitive text and graphic rectangles inside title blocks."""
    found = _strong_detector_rects(page)
    existing = get_existing_redactions_index(page)

    for value, _category, rect in find_labeled_field_values(page):
        found.append(fitz.Rect(rect))
    for value, rect in find_stamp_orgs(page):
        found.append(fitz.Rect(rect))
    for _box, cells in [find_sensitive_table_cells(page)]:
        found.extend(fitz.Rect(rect) for _value, _category, rect in cells)

    stats: Dict[str, int] = defaultdict(int)
    found.extend(find_stamps(page, stats))
    found.extend(find_logos(page, stats))
    found.extend(find_consultant_blocks(page))

    for line_text, line_tokens, _spans in lines(tokens(page)):
        text = re.sub(r"\s+", " ", line_text).strip()
        words = re.findall(r"[A-Za-z]{2,}", text)
        if not text or not text.isupper() or not 2 <= len(words) <= 5:
            continue
        if protected(text) or len(text) > 80:
            continue
        rect = fitz.Rect(line_tokens[0].rect)
        for token in line_tokens[1:]:
            rect |= token.rect
        if any(not (rect & region).is_empty for region in title_rects):
            found.append(rect)

    return [
        rect for rect in found
        if not rect.is_empty and not existing.is_redacted(rect, threshold=0.70)
    ]


def process_pdf(source: Path, output: Path) -> Dict[str, object]:
    start = time.time()
    doc = fitz.open(source)
    page_count = doc.page_count
    stats: Dict[str, int] = defaultdict(int)
    title_edges: Dict[str, int] = defaultdict(int)
    title_regions: List[Tuple[int, str, fitz.Rect]] = []
    try:
        learn_logos(doc)
        learn_raster_logos(doc)
        for page_number, page in enumerate(doc, 1):
            regions = titleblock_regions(page)
            for edge, region in regions:
                title_edges[edge] += 1
                title_regions.append((page_number, edge, region))

            title_rects = [region for _edge, region in regions]
            for rect in _precise_rects(page, title_rects):
                page.add_redact_annot(rect, fill=config.FILL_RGB, cross_out=False)
                stats["strong_pattern_boxes"] += 1

            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_REMOVE,
                graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                text=fitz.PDF_REDACT_TEXT_REMOVE,
            )
            stats["titleblock_boxes"] += len(title_rects)

        scrub(doc, stats)
        output.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output), garbage=4, deflate=True, clean=True)
    finally:
        doc.close()

    return {
        "file": source.name,
        "pages": page_count,
        "titleblock_boxes": stats["titleblock_boxes"],
        "strong_pattern_boxes": stats["strong_pattern_boxes"],
        "titleblock_edges": dict(title_edges),
        "output": str(output),
        "time_seconds": round(time.time() - start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast title-block PDF redaction")
    parser.add_argument("input", type=Path, help="Already-redacted or source PDF")
    parser.add_argument(
        "-o", "--output",
        type=Path,
        help="Output PDF path (default: <input>_fast_redacted.pdf)",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input PDF does not exist: {args.input}")
    output = args.output or args.input.with_name(f"{args.input.stem}_fast_redacted.pdf")
    result = process_pdf(args.input.resolve(), output.resolve())
    summary = output.with_name(f"{output.stem}_summary.json")
    summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
