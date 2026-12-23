import fitz
from collections import defaultdict
import pytest
from redact_drawings.detection.tables import find_sensitive_table_cells, SENSITIVE_COLUMN_HEADER_RX
from redact_drawings.engine.planner import page_boxes
from redact_drawings.engine.scanner import scan


def test_sensitive_column_header_regex():
    # Sensitive headers must match
    assert SENSITIVE_COLUMN_HEADER_RX.search("MANUFACTURER") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("MANUFACTURERS") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("MFR.") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("MFG") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("VENDOR") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("LOCAL REP") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("SALES REPRESENTATIVE") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("CONTACT PERSON") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("PHONE NO") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("EMAIL ADDRESS") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("ORGANIZATION") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("PREPARED BY") is not None
    assert SENSITIVE_COLUMN_HEADER_RX.search("DRAWN BY") is not None

    # Benign engineering headers must NOT match
    assert SENSITIVE_COLUMN_HEADER_RX.search("TAG") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("MARK") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("ITEM DESCRIPTION") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("CFM") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("GPM") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("VOLTAGE") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("MODEL NUMBER") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("FINISH") is None
    assert SENSITIVE_COLUMN_HEADER_RX.search("REMARKS") is None


def test_bordered_table_column_redaction():
    doc = fitz.open()
    page = doc.new_page(width=800, height=500)

    # 4-column bordered table
    page.draw_rect(fitz.Rect(50, 50, 750, 80), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(200, 50), fitz.Point(200, 250), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(400, 50), fitz.Point(400, 250), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(600, 50), fitz.Point(600, 250), color=(0, 0, 0), width=1)
    page.draw_rect(fitz.Rect(50, 80, 750, 160), color=(0, 0, 0), width=1)
    page.draw_rect(fitz.Rect(50, 160, 750, 250), color=(0, 0, 0), width=1)

    # Headers
    page.insert_text(fitz.Point(60, 70), "ITEM / TAG", fontsize=10)
    page.insert_text(fitz.Point(210, 70), "SPECIFICATION", fontsize=10)
    page.insert_text(fitz.Point(410, 70), "MANUFACTURER", fontsize=10)
    page.insert_text(fitz.Point(610, 70), "LOCAL CONTACT", fontsize=10)

    # Row 1
    page.insert_text(fitz.Point(60, 120), "P-101", fontsize=10)
    page.insert_text(fitz.Point(210, 120), "Centrifugal Chilled Water Pump", fontsize=10)
    page.insert_text(fitz.Point(410, 120), "Armstrong Fluid Tech", fontsize=10)
    page.insert_text(fitz.Point(610, 120), "John Doe 555-0199", fontsize=10)

    # Row 2
    page.insert_text(fitz.Point(60, 200), "EF-1", fontsize=10)
    page.insert_text(fitz.Point(210, 200), "Rooftop Exhaust Fan", fontsize=10)
    page.insert_text(fitz.Point(410, 200), "Greenheck Fan Corp", fontsize=10)
    page.insert_text(fitz.Point(610, 200), "Jane Smith 555-0188", fontsize=10)

    redact_boxes, candidates = find_sensitive_table_cells(page)

    assert len(redact_boxes) > 0
    candidate_texts = [c[0] for c in candidates]
    assert "Armstrong Fluid Tech" in candidate_texts
    assert "John Doe 555-0199" in candidate_texts
    assert "Greenheck Fan Corp" in candidate_texts
    assert "Jane Smith 555-0188" in candidate_texts

    # Non-sensitive columns must NOT be in candidates
    assert "P-101" not in candidate_texts
    assert "Centrifugal Chilled Water Pump" not in candidate_texts


def test_borderless_schedule_column_redaction():
    doc = fitz.open()
    page = doc.new_page(width=800, height=400)

    # Header line
    page.insert_text(fitz.Point(50, 50), "EQUIPMENT TAG", fontsize=10)
    page.insert_text(fitz.Point(250, 50), "MANUFACTURER", fontsize=10)
    page.insert_text(fitz.Point(500, 50), "SALES REP & PHONE", fontsize=10)

    # Data row 1
    page.insert_text(fitz.Point(50, 80), "AHU-1", fontsize=10)
    page.insert_text(fitz.Point(250, 80), "Carrier Air Conditioning", fontsize=10)
    page.insert_text(fitz.Point(500, 80), "Bob Taylor 555-4321", fontsize=10)

    # Data row 2
    page.insert_text(fitz.Point(50, 110), "CH-1", fontsize=10)
    page.insert_text(fitz.Point(250, 110), "Trane Commercial Systems", fontsize=10)
    page.insert_text(fitz.Point(500, 110), "Alice Brown 555-8765", fontsize=10)

    redact_boxes, candidates = find_sensitive_table_cells(page)

    assert len(redact_boxes) > 0
    candidate_texts = [c[0] for c in candidates]
    assert any("Carrier" in t for t in candidate_texts)
    assert any("Trane" in t for t in candidate_texts)
    assert any("Bob Taylor" in t for t in candidate_texts)
    assert any("Alice Brown" in t for t in candidate_texts)

    # Equipment tags must NOT be redacted
    assert not any("AHU-1" == t for t in candidate_texts)
    assert not any("CH-1" == t for t in candidate_texts)


def test_end_to_end_table_redaction_in_planner():
    doc = fitz.open()
    page = doc.new_page(width=800, height=400)
    page.insert_text(fitz.Point(50, 50), "EQUIPMENT TAG", fontsize=10)
    page.insert_text(fitz.Point(250, 50), "MANUFACTURER", fontsize=10)
    page.insert_text(fitz.Point(500, 50), "CONTACT PERSON", fontsize=10)

    page.insert_text(fitz.Point(50, 80), "AHU-1", fontsize=10)
    page.insert_text(fitz.Point(250, 80), "Lutron Electronics", fontsize=10)
    page.insert_text(fitz.Point(500, 80), "David Miller 555-1122", fontsize=10)

    stats = defaultdict(int)
    boxes, art, quads = page_boxes(page, [], stats, split=True)

    # Table column boxes must be recorded
    assert stats["table_column_boxes"] > 0
    assert len(boxes) > 0

