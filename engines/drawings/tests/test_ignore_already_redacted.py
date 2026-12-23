import fitz
import pytest

from redact_drawings.core import config
from redact_drawings.core.geometry import get_existing_redactions, is_already_redacted
from redact_drawings.core.models import tokens
from redact_drawings.engine.scanner import scan
from redact_drawings.engine.planner import plan_page


def test_ignore_already_redacted_tokens_and_candidates():
    # Create test document with text and a pre-existing black redaction box
    doc = fitz.open()
    page = doc.new_page(width=1000, height=800)

    # Insert text 1: "8750 N Central Expy, Dallas, TX 75201" at (100, 100)
    # Insert text 2: "John Doe Architect" at (100, 200)
    page.insert_text((100, 100), "8750 N Central Expy, Dallas, TX 75201", fontsize=12)
    page.insert_text((100, 200), "John Doe Architect", fontsize=12)

    # Simulate an existing black redaction box covering "John Doe Architect"
    # Rect around (95, 185, 300, 215)
    existing_box = fitz.Rect(95, 185, 300, 215)
    page.draw_rect(existing_box, color=(0, 0, 0), fill=(0, 0, 0))

    # Verify detection of existing redaction box
    redacts = get_existing_redactions(page)
    assert len(redacts) >= 1
    assert is_already_redacted(existing_box, redacts)

    # Verify tokens() ignores text inside existing black box
    toks = tokens(page, filter_redacted=True)
    tok_texts = [t.text for t in toks]
    # "John", "Doe" should NOT be present in tokens
    assert "John" not in tok_texts
    assert "Doe" not in tok_texts
    # Unredacted address words SHOULD be present
    assert "Central" in tok_texts

    # Verify scan() ignores already-redacted items
    cands = scan(doc)
    cand_texts = [c.text for c in cands]
    assert not any("John" in ct for ct in cand_texts)
    # Unredacted address or street name should be detected
    assert any("Central Expy" in ct or "Dallas" in ct or "75201" in ct for ct in cand_texts)

    doc.close()
