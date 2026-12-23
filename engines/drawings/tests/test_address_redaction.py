import fitz
from collections import defaultdict
import pytest
from redact_drawings.detection.detectors import DETECTORS
from redact_drawings.engine.planner import page_boxes
from redact_drawings.detection.fields import find_labeled_field_values, find_sensitive_field_labels
from redact_drawings.engine.scanner import scan


def test_full_address_detector():
    full_addr_rx = next(rx for cat, conf, rx in DETECTORS if cat == "full_address")
    
    # 1. Full address with suite, city, state, zip+4
    text1 = "Consultant: 30 Wade Park Boulevard, Suite 400, Glen Allen, VA 23060-9278"
    m1 = full_addr_rx.search(text1)
    assert m1 is not None
    assert "30 Wade Park Boulevard" in m1.group(0)
    assert "Glen Allen, VA 23060-9278" in m1.group(0)

    # 2. Full address with street, city, state, zip
    text2 = "Site: 1806 Emmet Street South, Charlottesville, VA 22903"
    m2 = full_addr_rx.search(text2)
    assert m2 is not None
    assert "1806 Emmet Street South" in m2.group(0)
    assert "Charlottesville, VA 22903" in m2.group(0)

    # 3. Full address without comma between city and state
    text3 = "Office: 123 Main Street Dallas TX 75201"
    m3 = full_addr_rx.search(text3)
    assert m3 is not None
    assert "123 Main Street" in m3.group(0)
    assert "Dallas TX 75201" in m3.group(0)

    # 4. Indian address format with 6-digit PIN code
    text4 = "Branch: 100 MG Road, Bangalore, Karnataka 560001"
    m4 = full_addr_rx.search(text4)
    assert m4 is not None
    assert "100 MG Road" in m4.group(0)
    assert "560001" in m4.group(0)


def test_city_state_zip_is_high_confidence():
    city_detectors = [d for d in DETECTORS if d[0] == "city_state_zip"]
    assert len(city_detectors) > 0
    # Every city_state_zip detector must be HIGH confidence so it is never skipped
    for cat, conf, rx in city_detectors:
        assert conf == "high"


def test_city_state_zip_matches():
    city_rxs = [rx for cat, _conf, rx in DETECTORS if cat == "city_state_zip"]

    samples = [
        "Charlottesville, VA 22903",
        "CHARLOTTESVILLE VA 22903",
        "Glen Allen, VA 23060-9278",
        "Charlottesville, VA",
        "Richmond, Virginia 23219",
        "Mumbai, Maharashtra 400001",
    ]

    for sample in samples:
        matched = any(rx.search(sample) for rx in city_rxs)
        assert matched, f"Failed to match city/state/zip in: '{sample}'"


def test_pin_and_zip_detectors():
    pin_rxs = [rx for cat, conf, rx in DETECTORS if cat == "pin_code"]
    assert len(pin_rxs) > 0

    samples = [
        "PIN: 560001",
        "PIN CODE: 110001",
        "ZIP: 22903",
        "ZIP CODE: 23060-9278",
        "23060-9278",
        "POSTAL CODE: 22902",
    ]

    for sample in samples:
        matched = any(rx.search(sample) for rx in pin_rxs)
        assert matched, f"Failed to match PIN/ZIP code in: '{sample}'"


def test_suite_line_is_high_confidence():
    suite_detectors = [d for d in DETECTORS if d[0] == "suite_line"]
    assert len(suite_detectors) > 0
    assert all(d[1] == "high" for d in suite_detectors)


def test_labeled_address_field():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 100), "PROJECT ADDRESS: 1806 EMMET STREET SOUTH", fontsize=12)
    
    results = find_labeled_field_values(page)
    address_values = [v for v, cat, _rect in results if cat == "address_value"]
    assert len(address_values) > 0
    assert "1806 EMMET STREET SOUTH" in address_values[0]

    sensitive_labels = find_sensitive_field_labels(page)
    assert len(sensitive_labels) > 0


def test_end_to_end_address_redaction_in_planner():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 100), "30 Wade Park Boulevard, Suite 400, Glen Allen, VA 23060-9278", fontsize=12)
    page.insert_text(fitz.Point(100, 200), "CHARLOTTESVILLE, VA 22903", fontsize=12)
    page.insert_text(fitz.Point(100, 300), "PIN CODE: 560001", fontsize=12)

    stats = defaultdict(int)
    boxes, art, quads = page_boxes(page, [], stats, split=True)

    # In DETECTOR_PASS, all three must be boxed automatically
    assert stats["detector_pass"] >= 3
    assert len(boxes) >= 3
    # Nothing should have been refused as a glossary dimension
    assert stats["refused_glossary"] == 0


def test_dimensions_not_falsely_redacted():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 100), 'PROVIDE 2" RIGID INSULATION AT 24" O.C.', fontsize=12)
    page.insert_text(fitz.Point(100, 200), 'CONTROL JOINT AT 12\' - 6" MAXIMUM SPACING', fontsize=12)
    page.insert_text(fitz.Point(100, 300), 'MINIMUM 20 SQUARE FEET FLOOR CLEARANCE', fontsize=12)

    stats = defaultdict(int)
    boxes, art, quads = page_boxes(page, [], stats, split=True)

    # Architectural specs & dimensions must not be boxed
    assert len(boxes) == 0
    assert len(quads) == 0


def test_scan_candidate_address_confidence():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 100), "310 East Market Street, Charlottesville, VA 22902", fontsize=12)
    page.insert_text(fitz.Point(100, 200), "PIN CODE: 560001", fontsize=12)

    cands = scan(doc)
    addr_cands = [c for c in cands if c.cat in ("full_address", "street_address", "city_state_zip", "pin_code")]
    assert len(addr_cands) >= 2
    # All must have confidence "high" so they are automatically redacted
    for c in addr_cands:
        assert c.conf == "high"
