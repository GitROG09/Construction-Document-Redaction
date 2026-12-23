import fitz
import pytest

from redact_drawings.engine.gpt4o_scanner import (
    is_generic_term,
    gpt4o_items_to_boxes,
    get_gpt4o_client,
    redact_drawing_gpt4o,
)


def test_is_generic_term():
    # Generic compliance, legends, notes, titles
    assert is_generic_term("Interior Lighting Compliance Certificate") is True
    assert is_generic_term("COMcheck Software Version") is True
    assert is_generic_term("ISSUED FOR DESIGN DEVELOPMENT") is True
    assert is_generic_term("SITE PLAN") is True
    assert is_generic_term("LIGHTING LEGEND") is True
    assert is_generic_term("ELECTRICAL COVER SHEET") is True

    # Drawing titles, floor plans, notes that naive scanners misidentify as companies
    assert is_generic_term("INTERIOR FINISH PLAN - LEVEL 02 - PLAZA PLAN") is True
    assert is_generic_term("FURNITURE PLAN GENERAL NOTES") is True
    assert is_generic_term("Hardscape Details - 12th Floor") is True
    assert is_generic_term("Existing Stone Pavers") is True
    assert is_generic_term("Existing Scored Material") is True

    # Sheet numbers and dates
    assert is_generic_term("A11-12") is True
    assert is_generic_term("A13-12") is True
    assert is_generic_term("A44-02") is True
    assert is_generic_term("2026-07-17") is True

    # Sensitive entities MUST NOT be generic
    assert is_generic_term("HARWOOD STREET") is False
    assert is_generic_term("HARRY HINES BLVD.") is False
    assert is_generic_term("MOODY STREET") is False
    assert is_generic_term("PERKINS&WILL") is False
    assert is_generic_term("JJA") is False
    assert is_generic_term("James Pole") is False
    assert is_generic_term("Nancy J. Escano") is False
    assert is_generic_term("F-1290") is False


def test_gpt4o_items_to_boxes_no_generic_word_spray():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text((100, 100), "PERKINS&WILL ARCHITECTS", fontsize=12)
    page.insert_text((200, 200), "H A R W O O D   S T R E E T", fontsize=12)
    page.insert_text((300, 300), "GENERAL NOTES FOR LEVEL 1 PLAN", fontsize=12)

    items = [
        {"text": "PERKINS&WILL", "category": "company", "box_2d": [90, 95, 110, 250]},
        {"text": "HARWOOD STREET", "category": "street_name", "box_2d": [190, 195, 210, 400]},
        {"text": "Consultant Stamp", "category": "stamp", "box_2d": [500, 500, 600, 600]},
    ]

    boxes = gpt4o_items_to_boxes(page, items)
    assert len(boxes) >= 2
    # Ensure "GENERAL NOTES FOR LEVEL 1 PLAN" was NOT touched
    for b in boxes:
        # Notes line is at y=300
        assert not (280 <= b.y0 <= 320 and 280 <= b.y1 <= 320)
    doc.close()
