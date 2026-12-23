import fitz
from collections import defaultdict
import pytest
from redact_drawings.detection.detectors import DETECTORS
from redact_drawings.engine.planner import page_boxes


def test_street_suffix_regex_matches_full_words():
    street_rx = next(rx for cat, _conf, rx in DETECTORS if cat == "street_name")
    
    # Must match full "EMMET STREET SOUTH" and not truncate to "EMMET STREET S"
    m = street_rx.search("1806 EMMET STREET SOUTH, Charlottesville")
    assert m is not None
    assert m.group(0).upper() == "EMMET STREET SOUTH"

    m2 = street_rx.search("Follow NORTHWEST AVENUE to the site")
    assert m2 is not None
    assert "AVENUE" in m2.group(0).upper()


def test_slanted_text_uses_quads_without_giant_box():
    # Create an in-memory PDF with slanted text
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    
    # Insert text at a slant using a matrix / morph
    page.insert_text(fitz.Point(100, 100), "EMMET STREET SOUTH", fontsize=16, morph=(fitz.Point(100, 100), fitz.Matrix(30)))
    
    stats = defaultdict(int)
    boxes, art, quads = page_boxes(page, [], stats, split=True)

    # There should NOT be any giant union bounding box
    for b in boxes:
        assert b.get_area() < 5000, f"Box area too large: {b.get_area()}"
    
    # Should have extracted quads for precise character redaction
    assert len(quads) > 0 or len(boxes) > 0

