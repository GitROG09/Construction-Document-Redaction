"""
Tests for person roles (designed by, drawn by, checked by, approved by, etc.),
organization names, project names, and project numbers.
"""

from collections import defaultdict
import fitz
import pytest

from redact_drawings.core import config
from redact_drawings.detection.detectors import DETECTORS, compile_terms
from redact_drawings.detection.fields import find_labeled_field_values, find_sensitive_field_labels
from redact_drawings.engine.planner import plan_page
from redact_drawings.engine.executor import apply_plan
from redact_drawings.engine.scanner import scan


def test_labelled_person_detector_variations():
    """Verify labelled_person detector matches various roles, typos, initials, and names."""
    person_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "labelled_person"), None)
    assert person_rx is not None

    samples = [
        ("DESIGNED BY: ABC", "ABC"),
        ("DESINGED BY: ABC", "ABC"),
        ("DRAWN BY: J. DOE", "J. DOE"),
        ("CHECKED BY: JRS", "JRS"),
        ("APPROVED BY: Nancy J. Esgano", "Nancy J. Esgano"),
        ("REVIEWED BY: M. SMITH", "M. SMITH"),
        ("DRAFTED BY: XYZ", "XYZ"),
        ("CAD BY: JD", "JD"),
        ("PROJECT ARCHITECT: Robert Lee", "Robert Lee"),
        ("PRINCIPAL IN CHARGE: John Doe", "John Doe"),
        ("DRAWN BY  ABC", "ABC"),
        ("CHECKED BY - JRS", "JRS"),
    ]

    for line, expected_val in samples:
        m = person_rx.search(line)
        assert m is not None, f"Expected labelled_person to match '{line}'"
        assert m.group(1).strip() == expected_val, f"Expected value '{expected_val}', got '{m.group(1)}'"


def test_project_name_and_number_detectors():
    """Verify project_name and project_number high confidence detectors."""
    name_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "project_name"), None)
    assert name_rx is not None
    m_name = name_rx.search("PROJECT NAME: Harwood Tower Phase 2")
    assert m_name is not None
    assert m_name.group(1).strip() == "Harwood Tower Phase 2"

    num_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "project_number"), None)
    assert num_rx is not None
    m_num = num_rx.search("PROJECT NO: 2024-0045")
    assert m_num is not None
    m_comm = num_rx.search("COMM NO: 98765")
    assert m_comm is not None


def test_labelled_company_detector():
    """Verify labelled_company detector matches entities without requiring Inc/LLC suffix."""
    co_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "labelled_company"), None)
    assert co_rx is not None

    samples = [
        "Client: Harvard University",
        "Owner: City of Dallas",
        "Developer: Trammell Crow",
        "Contractor: Turner Construction",
        "Architect: Perkins & Will",
        "Consultant: JJA",
    ]
    for line in samples:
        m = co_rx.search(line)
        assert m is not None, f"Expected labelled_company to match '{line}'"


def test_multiline_block_role_and_project_extraction():
    """Verify extraction when multiple fields are in a single multiline text block."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # A single block with multiple lines in the title block margin
    block_text = (
        "PROJECT NAME: Dallas Innovation Center\n"
        "PROJECT NO: 23-4567\n"
        "DESIGNED BY: ABC\n"
        "DRAWN BY: JRS\n"
        "CHECKED BY: MKL\n"
        "APPROVED BY: J. DOE\n"
    )
    page.insert_text(fitz.Point(820, 100), block_text, fontsize=9)

    values = find_labeled_field_values(page)
    val_map = {category: val for val, category, _rect in values}

    assert "project_name" in val_map
    assert "Dallas Innovation Center" in val_map["project_name"]

    assert "project_number" in val_map
    assert "23-4567" in val_map["project_number"]

    # Role values extracted
    role_vals = [val for val, cat, _rect in values if cat == "role_value"]
    assert any("ABC" in v for v in role_vals)
    assert any("JRS" in v for v in role_vals)
    assert any("MKL" in v for v in role_vals)
    assert any("DOE" in v for v in role_vals)

    doc.close()


def test_adjacent_cell_drawn_by_and_project_name():
    """Verify when label is in one block/cell and value is in adjacent block/cell."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # Label cell
    page.insert_text(fitz.Point(800, 300), "DRAWN BY:", fontsize=9)
    # Value cell horizontally adjacent (e.g. 60 pt to the right)
    page.insert_text(fitz.Point(860, 300), "XYZ", fontsize=9)

    # Project Name stacked: label above, value below
    page.insert_text(fitz.Point(800, 350), "PROJECT TITLE", fontsize=9)
    page.insert_text(fitz.Point(800, 370), "West Campus Renovation", fontsize=10)

    values = find_labeled_field_values(page)
    val_texts = [v[0] for v in values]
    assert any("XYZ" in v for v in val_texts)
    assert any("West Campus Renovation" in v for v in val_texts)

    doc.close()


def test_end_to_end_planning_and_execution():
    """Verify that plan_page and apply_plan redact both labels and values completely."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    page.insert_text(fitz.Point(800, 200), "PROJECT NAME: Harwood Tower", fontsize=10)
    page.insert_text(fitz.Point(800, 220), "JOB NO: 12345", fontsize=9)
    page.insert_text(fitz.Point(800, 240), "DESINGED BY: ABC", fontsize=9)
    page.insert_text(fitz.Point(800, 260), "DRAWN BY: JRS", fontsize=9)
    page.insert_text(fitz.Point(800, 280), "CHECKED BY: MKL", fontsize=9)
    page.insert_text(fitz.Point(800, 300), "CLIENT: University of Texas", fontsize=9)

    stats = defaultdict(int)
    pats = compile_terms(config.ALWAYS_REDACT)
    plan = plan_page(page, pats, stats)
    apply_plan(page, plan, stats)

    rem = page.get_text()
    assert "Harwood Tower" not in rem
    assert "12345" not in rem
    assert "ABC" not in rem
    assert "JRS" not in rem
    assert "MKL" not in rem
    assert "University of Texas" not in rem

    doc.close()

