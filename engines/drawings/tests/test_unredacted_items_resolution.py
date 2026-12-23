"""
Tests verifying clean solid redaction of:
1. Civil/site letter-spaced streets (HARWOOD STREET, HARRY HINES BLVD.)
2. Brand/project marks (HARWOOD DISTRICT)
3. Consultant blocks (JJA logo, discipline, suite, fax, F-1290 registration)
4. Circular professional seals (LICENSED ARCHITECT, NANCY J. ESCANO, NO. C22219, STATE OF CALIFORNIA)
"""

from collections import defaultdict
import fitz
import pytest

from redact_drawings.core.models import PagePlan
from redact_drawings.engine.planner import plan_page
from redact_drawings.detection.consultants import find_consultant_blocks
from redact_drawings.detection.stamps import find_stamps
from redact_drawings.core.geometry import ExistingRedactionsIndex, is_already_redacted


def test_letter_spaced_street_solid_box_not_quads():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(100, 200), "H A R W O O D   S T R E E T", fontsize=12)

    stats = defaultdict(int)
    plan = plan_page(page, [], stats)

    # Must produce a solid text box covering the street name, NOT quads
    assert len(plan.text) >= 1
    assert len(plan.quads) == 0, "Expected solid box instead of quads"
    assert any(b.x0 <= 110 for b in plan.text)


def test_harwood_district_brand_detection():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)
    page.insert_text(fitz.Point(50, 50), "HARWOOD DISTRICT", fontsize=14)

    stats = defaultdict(int)
    plan = plan_page(page, [], stats)
    assert len(plan.text) >= 1
    assert any(b.x0 <= 60 and b.y0 <= 60 for b in plan.text)


def test_jja_consultant_block_unification_on_rotated_page():
    doc = fitz.open()
    # 270 degree rotation page (mediabox 2160x3024, rect 3024x2160)
    page = doc.new_page(width=2160, height=3024)
    page.set_rotation(270)

    # Insert JJA consultant elements near margin (x: 80-140, y: 2480-2640)
    page.insert_text(fitz.Point(130, 2490), "Mechanical and Electrical Engineers", fontsize=10)
    page.insert_text(fitz.Point(120, 2520), "Suite M-2100 LB 32", fontsize=10)
    page.insert_text(fitz.Point(110, 2560), "Fax: (214) 739-1777", fontsize=10)
    page.insert_text(fitz.Point(80, 2620), "TBPE Firm F-1290", fontsize=10)

    # Insert vector drawing representing JJA logo mark
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(170, 2580, 215, 2640))
    shape.finish(fill=(0, 0, 0))
    shape.commit()

    stats = defaultdict(int)
    boxes = find_consultant_blocks(page, stats)
    assert len(boxes) >= 1, "Expected consultant block to be detected on rotated page"

    card = boxes[0]
    # Check that the unified card bounds encompasses registration F-1290 and logo
    assert card.x0 <= 85, f"Expected card.x0 <= 85 to cover F-1290, got {card.x0}"
    assert card.x1 >= 210, f"Expected card.x1 >= 210 to cover JJA logo, got {card.x1}"
    assert card.y0 <= 2500, f"Expected card.y0 <= 2500, got {card.y0}"
    assert card.y1 >= 2630, f"Expected card.y1 >= 2630, got {card.y1}"


def test_circular_stamp_not_skipped_by_tiny_interior_box():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=1000)

    # Draw circular curve in edge band
    shape = page.new_shape()
    center = fitz.Point(900, 900)
    shape.draw_circle(center, 50)
    shape.finish(color=(0, 0, 0), width=2)
    shape.commit()

    # Insert seal text runs
    page.insert_text(fitz.Point(870, 875), "LICENSED ARCHITECT", fontsize=8)
    page.insert_text(fitz.Point(860, 900), "NANCY J. ESCANO", fontsize=8)
    page.insert_text(fitz.Point(875, 915), "NO. C22219", fontsize=8)
    page.insert_text(fitz.Point(865, 930), "STATE OF CALIFORNIA", fontsize=8)

    # Pre-existing tiny redaction box in center (e.g. 10x20 pt covering only ~2% of stamp)
    tiny_box = fitz.Rect(895, 895, 905, 905)
    existing_idx = ExistingRedactionsIndex([tiny_box])

    stamp_rect = fitz.Rect(845, 845, 955, 955)
    # The large stamp MUST NOT be considered already redacted
    assert not existing_idx.is_redacted(stamp_rect, threshold=0.80)

    stats = defaultdict(int)
    stamps = find_stamps(page, stats)
    assert len(stamps) >= 1
    assert stamps[0].x0 <= 855 and stamps[0].x1 >= 945
