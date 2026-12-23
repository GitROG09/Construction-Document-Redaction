"""
Tests for stamps, professional seals, letter-spaced street names, consultant blocks, and logos.
"""

from collections import defaultdict
import fitz
import pytest

from redact_drawings.core import config
from redact_drawings.detection.detectors import DETECTORS, compile_terms
from redact_drawings.detection.stamps import find_stamps
from redact_drawings.detection.consultants import find_consultant_blocks
from redact_drawings.detection.logos import find_logos
from redact_drawings.engine.planner import plan_page, page_boxes
from redact_drawings.engine.executor import apply_plan
from redact_drawings.engine.scanner import scan


def test_letter_spaced_street_detector():
    """Verify letter-spaced street names (like HARWOOD STREET and HARRY HINES BLVD.) are detected."""
    letter_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "letter_spaced_street"), None)
    assert letter_rx is not None

    samples = [
        "H A R W O O D   S T R E E T",
        "H A R R Y   H I N E S   B L V D .",
        "H A R R Y   H I N E S   B L V D",
        "HARWOOD   S T R E E T",
        "H A R W O O D   STREET",
        "HARWOOD STREET",
    ]
    for s in samples:
        m = letter_rx.search(s)
        assert m is not None, f"Expected letter_spaced_street to match '{s}'"


def test_compile_terms_letter_spaced():
    """Verify compile_terms matches both normal and letter-spaced variants of terms."""
    pats = compile_terms(["Harwood Street", "Harry Hines Blvd."])
    assert len(pats) == 2

    # Matches normal text
    assert pats[0].search("Harwood Street") is not None
    assert pats[1].search("Harry Hines Blvd.") is not None

    # Matches wide letter-spaced text
    assert pats[0].search("H A R W O O D   S T R E E T") is not None
    assert pats[1].search("H A R R Y   H I N E S   B L V D .") is not None


def test_firm_registration_and_suite_lb():
    """Verify firm registration (e.g. F-1290) and Suite LB line detectors."""
    f_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "firm_registration_number"), None)
    assert f_rx is not None
    assert f_rx.search("TBPE Firm F-1290") is not None
    assert f_rx.search("F-1290") is not None

    suite_rx = next((rx for cat, _conf, rx in DETECTORS if cat == "suite_lb_line"), None)
    assert suite_rx is not None
    assert suite_rx.search("Suite M-2100 LB 32") is not None


def test_stamp_word_detection():
    """Verify finding the word 'stamp' or 'seal' triggers stamp boundary redaction."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # Insert a stamp compartment in the title block margin
    # Title block column: x in [800, 980]
    page.insert_text(fitz.Point(820, 200), "ARCHITECT'S STAMP:", fontsize=10)
    page.insert_text(fitz.Point(820, 220), "Registration No. 12345", fontsize=9)

    # Draw border box around stamp
    rect = fitz.Rect(810, 180, 960, 340)
    shape = page.new_shape()
    shape.draw_rect(rect)
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    stamps = find_stamps(page)
    assert len(stamps) >= 1
    # Check that the stamp bounding box covers the stamp compartment
    assert stamps[0].x0 <= 815 and stamps[0].x1 >= 955
    assert stamps[0].y0 <= 185 and stamps[0].y1 >= 335

    doc.close()


def test_circular_architect_seal_detection():
    """Verify detection and redaction of circular architect stamp (Nancy J. Esgano, State of California)."""
    doc = fitz.open()
    page = doc.new_page(width=1200, height=800)

    # Professional seal in edge band
    page.insert_text(fitz.Point(1020, 300), "LICENSED ARCHITECT", fontsize=10)
    page.insert_text(fitz.Point(1020, 320), "NANCY J. ESGANO", fontsize=10)
    page.insert_text(fitz.Point(1020, 340), "NO. C22219", fontsize=9)
    page.insert_text(fitz.Point(1020, 360), "STATE OF CALIFORNIA", fontsize=10)

    # Circular vector boundary
    shape = page.new_shape()
    shape.draw_oval(fitz.Rect(1000, 280, 1160, 440))
    shape.finish(color=(0, 0, 0), width=1.5)
    shape.commit()

    stats = defaultdict(int)
    pats = compile_terms(config.ALWAYS_REDACT)
    plan = plan_page(page, pats, stats)

    # Seal should be in art or text/boxes
    all_boxes = plan.art + plan.text
    assert len(all_boxes) >= 1

    # Apply redactions and verify layout
    apply_plan(page, plan, stats)
    # Check text inside seal is redacted
    rem_text = page.get_text()
    assert "NANCY J. ESGANO" not in rem_text
    assert "C22219" not in rem_text

    doc.close()


def test_consultant_block_unification():
    """Verify consultant block (JJA, logo mark, discipline, address, F-1290) is unified and redacted."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # Edge band title block consultant cell: x in [800, 980]
    # Top logo/initials
    page.insert_text(fitz.Point(820, 400), "JJA", fontsize=16)
    # Drawing icon next to JJA
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(805, 385, 818, 410))
    shape.finish(fill=(0, 0, 0), width=0.5)
    shape.commit()

    # Consultant discipline & contact lines
    page.insert_text(fitz.Point(805, 420), "Mechanical and Electrical Engineering", fontsize=8)
    page.insert_text(fitz.Point(805, 435), "Suite M-2100 LB 32", fontsize=8)
    page.insert_text(fitz.Point(805, 450), "Tel 214-555-0100 Fax 214-555-0101", fontsize=8)
    page.insert_text(fitz.Point(805, 465), "F-1290", fontsize=8)

    # Horizontal divider under cell
    shape = page.new_shape()
    shape.draw_line(fitz.Point(800, 475), fitz.Point(980, 475))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    blocks = find_consultant_blocks(page)
    assert len(blocks) >= 1
    # Check that JJA at top and F-1290 at bottom are both contained within the unified box
    cb = blocks[0]
    assert cb.y0 <= 390
    assert cb.y1 >= 465

    # Check that whole page planning redacts it completely
    stats = defaultdict(int)
    pats = compile_terms(config.ALWAYS_REDACT)
    plan = plan_page(page, pats, stats)
    apply_plan(page, plan, stats)

    rem_text = page.get_text()
    assert "JJA" not in rem_text
    assert "Mechanical" not in rem_text
    assert "Suite M-2100" not in rem_text
    assert "F-1290" not in rem_text

    doc.close()


def test_harwood_district_and_street_redaction():
    """Verify Harwood District logo and Harwood Street letter-spaced CAD names are redacted."""
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # Harwood District in margin
    page.insert_text(fitz.Point(820, 100), "HARWOOD DISTRICT", fontsize=12)

    # Wide letter-spaced street on drawing
    page.insert_text(fitz.Point(200, 300), "H A R W O O D   S T R E E T", fontsize=10)
    page.insert_text(fitz.Point(200, 400), "H A R R Y   H I N E S   B L V D .", fontsize=10)

    stats = defaultdict(int)
    pats = compile_terms(config.ALWAYS_REDACT)
    plan = plan_page(page, pats, stats)
    apply_plan(page, plan, stats)

    rem_text = page.get_text()
    assert "HARWOOD DISTRICT" not in rem_text
    assert "H A R W O O D   S T R E E T" not in rem_text
    assert "H A R R Y   H I N E S" not in rem_text

    doc.close()

