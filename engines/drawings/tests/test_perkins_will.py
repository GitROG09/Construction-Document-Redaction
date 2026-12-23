import fitz
from collections import defaultdict
import pytest
import re
from redact_drawings.detection.detectors import DETECTORS, compile_terms
from redact_drawings.engine.planner import page_boxes
from redact_drawings.engine.scanner import scan
from redact_drawings.detection.image_ocr import extract_sensitive_from_ocr
from redact_drawings.detection.logos import find_logos


def test_perkins_will_detector_matches_all_variations():
    brand_rx = next(rx for cat, conf, rx in DETECTORS if cat == "company_brand")

    variations = [
        "PERKINS&WILL",
        "Perkins&Will",
        "perkins&will",
        "PERKINS & WILL",
        "Perkins & Will",
        "perkins & will",
        "PERKINS+WILL",
        "Perkins+Will",
        "PERKINS + WILL",
        "Perkins + Will",
        "PERKINS AND WILL",
        "Perkins and Will",
        "PERKINS WILL",
        "Perkins Will",
        "Designed by PERKINS&WILL Architects of Record",
        "Copyright 2026 Perkins&Will",
    ]

    for v in variations:
        m = brand_rx.search(v)
        assert m is not None, f"Failed to match variation: '{v}'"


def test_compile_terms_perkins_will_flexibility():
    # If the user or review CSV contains "PERKINS&WILL"
    pats = compile_terms(["PERKINS&WILL"])
    assert len(pats) == 1
    rx = pats[0]

    # Must match across various drawing texts:
    assert rx.search("Sheet Title: PERKINS&WILL") is not None
    assert rx.search("Sheet Title: Perkins & Will") is not None
    assert rx.search("Sheet Title: PERKINS+WILL") is not None
    assert rx.search("Sheet Title: Perkins and Will") is not None
    assert rx.search("Sheet Title: perkins&will") is not None


def test_ocr_extracts_perkins_will():
    ocr_text = "Architectural Stamp - PERKINS&WILL - Project No 12345"
    findings = extract_sensitive_from_ocr(ocr_text)
    brand_findings = [f for f in findings if f[1] == "company_brand"]
    assert len(brand_findings) > 0
    assert "PERKINS&WILL" in brand_findings[0][0].upper()
    assert brand_findings[0][2] == "high"


def test_end_to_end_perkins_will_redaction():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 100), "PERKINS&WILL", fontsize=16)
    page.insert_text(fitz.Point(100, 200), "Perkins & Will Architects", fontsize=16)
    page.insert_text(fitz.Point(100, 300), "PERKINS+WILL DALLAS STUDIO", fontsize=16)

    stats = defaultdict(int)
    boxes, art, quads = page_boxes(page, [], stats, split=True)

    # In DETECTOR_PASS, all three must be boxed automatically
    assert stats["detector_pass"] >= 3
    assert len(boxes) >= 3

    # Also test find_logos catches PERKINS&WILL as logo text mark
    logo_boxes = find_logos(page, stats)
    assert len(logo_boxes) > 0

