#!/usr/bin/env python3
"""Create a non-destructive PDF preview for selecting manual redaction regions."""

from __future__ import annotations

import argparse
from pathlib import Path

import fitz


GRID_STEP = 100
GRID_COLOR = (0.1, 0.45, 1.0)
LABEL_COLOR = (1.0, 0.0, 0.0)


def add_coordinate_grid(page: fitz.Page, page_number: int) -> None:
    box = page.mediabox
    shape = page.new_shape()

    x = box.x0
    while x <= box.x1:
        shape.draw_line(fitz.Point(x, box.y0), fitz.Point(x, box.y1))
        x += GRID_STEP

    y = box.y0
    while y <= box.y1:
        shape.draw_line(fitz.Point(box.x0, y), fitz.Point(box.x1, y))
        y += GRID_STEP

    shape.finish(color=GRID_COLOR, width=0.35, stroke_opacity=0.55)
    shape.commit()

    label_rect = fitz.Rect(box.x0 + 8, box.y0 + 8, box.x0 + 150, box.y0 + 28)
    page.draw_rect(label_rect, color=LABEL_COLOR, fill=(1, 1, 1), width=0.8, overlay=True)
    page.insert_text(
        fitz.Point(label_rect.x0 + 4, label_rect.y1 - 6),
        f"PAGE {page_number}  |  coordinates: PDF points",
        fontsize=8,
        color=LABEL_COLOR,
        overlay=True,
    )


def create_preview(source: Path, output: Path) -> int:
    doc = fitz.open(source)
    try:
        for page_number, page in enumerate(doc, 1):
            add_coordinate_grid(page, page_number)
        output.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(output), garbage=4, deflate=True, clean=True)
        return doc.page_count
    finally:
        doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a non-destructive PDF with page numbers and coordinate grids."
    )
    parser.add_argument("input", type=Path, help="Source PDF")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Preview PDF path")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input PDF does not exist: {args.input}")
    pages = create_preview(args.input.resolve(), args.output.resolve())
    print(f"Created {args.output.resolve()} ({pages} pages)")


if __name__ == "__main__":
    main()
