"""
Detection and unification of consultant blocks in drawing title blocks.
Unifies consultant cards (e.g. firm logo, monogram, discipline, address, phone, registration)
into a single clean redaction box so that headers and logos like 'JJA' are never left exposed.
"""

from __future__ import annotations

import re
from typing import List, Tuple, Optional

import fitz

from ..core import config
from ..core.geometry import in_edge_band, merge
from ..core.glossary import CO_STRONG, CO_SOFT

# Indicators of consultant cards in title blocks
CONSULTANT_DISCIPLINE_RX = re.compile(
    r"\b(?:Mechanical(?:\s+and\s+Electrical)?|Electrical|Structural|Civil|Plumbing|MEP|"
    r"Consulting\s+Engineers?|Engineers?|Engineering|Landscape\s+Architects?|Architects?|"
    r"Interior\s+Design(?:ers?)?|Acoustical|Lighting\s+Design|"
    r"Irrigation(?:\s+Consulting|\s+Design)?|Irrigator|Landscape|Consulting,\s+and)\b",
    re.IGNORECASE
)

CONSULTANT_HEADER_RX = re.compile(
    r"^\s*(?:CONSULTANTS?|ENGINEERS?|PROJECT\s+CONSULTANTS?|ARCHITECTS?|OWNER'?S?|CLIENTS?|CONTRACTORS?|DEVELOPERS?)\s*:?\s*$",
    re.IGNORECASE
)

CONSULTANT_CONTACT_RX = re.compile(
    r"\b(?:Suite|Ste|LB\s+\d+|Fax|Tel|Phone|F\-\d{3,6}|TBPE|TBELS|TBPELS|P\.?O\.?\s*Box|"
    r"Office|Office:|L\.?I\.?C\.?\s*#?\d+|Texas\s+L\.?I\.?C\.?|Texas\s+Lic\.?|Lic\.?\s*#|"
    r"Denton|Austin|Dallas|Fort\s+Worth)\b",
    re.IGNORECASE
)

# Known consultant acronyms and firms
CONSULTANT_KNOWN_FIRMS_RX = re.compile(
    r"\b(?:JJA|JJA,?\s*Inc\.?|Campbell\s+Centre|WSP|Arup|Thornton\s+Tomasetti|KPFF|Buro\s+Happold|Walter\s+P\s+Moore|"
    r"Syska\s+Hennessy|Simpson\s+Gumpertz|Kimley\-Horn|Dunaway|Stantec|HDR|"
    r"James\s+Pole|Studio\s+Outside|Kent\s+Mendenhall|Mendenhall|Christopher\s+Diggs|Diggs)\b",
    re.IGNORECASE
)


def _find_dividers(page) -> Tuple[List[float], List[float]]:
    """Find horizontal and vertical divider lines in edge band."""
    from ..core.geometry import get_page_drawings
    h_dividers, v_dividers = [], []
    try:
        for dr in get_page_drawings(page):
            r = fitz.Rect(dr["rect"])
            if r.is_empty:
                continue
            if in_edge_band(r, page):
                if r.width >= 40.0 and r.height <= 3.0:
                    h_dividers.append((r.y0 + r.y1) / 2.0)
                elif r.height >= 40.0 and r.width <= 3.0:
                    v_dividers.append((r.x0 + r.x1) / 2.0)
    except Exception:
        pass
    return sorted(h_dividers), sorted(v_dividers)


def find_consultant_blocks(page, stats=None) -> List["fitz.Rect"]:
    """
    Locate full consultant blocks in the margin/title block and return unified bounding boxes.
    This ensures that when consultant addresses or contacts are redacted, the firm logo
    and name (e.g. 'JJA' + graphic mark) are unified and completely covered.
    """
    consultant_boxes: List["fitz.Rect"] = []
    blocks = page.get_text("blocks")
    page_rect = fitz.Rect(page.mediabox)

    # Collect text blocks in edge bands
    edge_text_blocks: List[Tuple[fitz.Rect, str]] = []
    for b in blocks:
        text = re.sub(r"\s+", " ", b[4]).strip()
        if not text:
            continue
        rect = fitz.Rect(b[:4])
        if in_edge_band(rect, page):
            edge_text_blocks.append((rect, text))

    if not edge_text_blocks:
        return []

    # Identify blocks that have consultant indicators
    consultant_hits: List[Tuple[fitz.Rect, str]] = []
    for rect, text in edge_text_blocks:
        has_disc = bool(CONSULTANT_DISCIPLINE_RX.search(text))
        has_header = bool(CONSULTANT_HEADER_RX.search(text))
        has_contact = bool(CONSULTANT_CONTACT_RX.search(text))
        has_firm = bool(CONSULTANT_KNOWN_FIRMS_RX.search(text))
        if has_disc or has_header or (has_contact and has_firm) or (has_disc and has_contact) or has_firm:
            consultant_hits.append((rect, text))

    if not consultant_hits:
        return []

    # Cluster related consultant text blocks into consultant cards
    cards: List[fitz.Rect] = []
    for rect, _text in consultant_hits:
        matched = False
        for i, card in enumerate(cards):
            x_overlap = min(card.x1, rect.x1) - max(card.x0, rect.x0)
            y_overlap = min(card.y1, rect.y1) - max(card.y0, rect.y0)
            x_gap = max(0.0, max(card.x0, rect.x0) - min(card.x1, rect.x1))
            y_gap = max(0.0, max(card.y0, rect.y0) - min(card.y1, rect.y1))
            if ((x_overlap > 10.0 and y_gap <= 65.0) or
                    (y_overlap > 10.0 and x_gap <= 65.0) or
                    (x_gap <= 40.0 and y_gap <= 40.0)):
                cards[i] = card | rect
                matched = True
                break
        if not matched:
            cards.append(fitz.Rect(rect))

    # Retrieve drawings once for dividers and logo artwork
    from ..core.geometry import get_page_drawings
    drawings_rects: List[fitz.Rect] = []
    h_dividers, v_dividers = _find_dividers(page)
    try:
        for dr in get_page_drawings(page):
            r = fitz.Rect(dr["rect"])
            if r.is_empty:
                continue
            if in_edge_band(r, page) and 5.0 <= r.width <= 250.0 and 5.0 <= r.height <= 250.0:
                drawings_rects.append(r)
    except Exception:
        pass

    for card in cards:
        expanded = fitz.Rect(card)

        # Include any text blocks in the same column/row within 65 pt
        for rect, _text in edge_text_blocks:
            x_overlap = min(expanded.x1, rect.x1) - max(expanded.x0, rect.x0)
            y_overlap = min(expanded.y1, rect.y1) - max(expanded.y0, rect.y0)
            x_gap = max(0.0, max(expanded.x0, rect.x0) - min(expanded.x1, rect.x1))
            y_gap = max(0.0, max(expanded.y0, rect.y0) - min(expanded.y1, rect.y1))
            if (x_overlap > 10.0 and y_gap <= 65.0) or (y_overlap > 10.0 and x_gap <= 65.0) or (x_gap <= 45.0 and y_gap <= 45.0):
                expanded |= rect

        # Include adjacent vector artwork (logo icons/monograms) directly above, beside, or inside card
        for dr_rect in drawings_rects:
            x_overlap = min(expanded.x1, dr_rect.x1) - max(expanded.x0, dr_rect.x0)
            y_overlap = min(expanded.y1, dr_rect.y1) - max(expanded.y0, dr_rect.y0)
            x_gap = max(0.0, max(expanded.x0, dr_rect.x0) - min(expanded.x1, dr_rect.x1))
            y_gap = max(0.0, max(expanded.y0, dr_rect.y0) - min(expanded.y1, dr_rect.y1))
            if (dr_rect & expanded).get_area() > 0 or (x_overlap > 10.0 and y_gap <= 65.0) or (y_overlap > 10.0 and x_gap <= 65.0):
                expanded |= dr_rect

        # Include raster images directly inside or adjacent to the card
        from ..core.geometry import get_page_image_rects
        for _xref, ir, _w, _h in get_page_image_rects(page):
            if ir.width > 350.0 or ir.height > 350.0:
                continue
            x_overlap = min(expanded.x1, ir.x1) - max(expanded.x0, ir.x0)
            y_overlap = min(expanded.y1, ir.y1) - max(expanded.y0, ir.y0)
            x_gap = max(0.0, max(expanded.x0, ir.x0) - min(expanded.x1, ir.x1))
            y_gap = max(0.0, max(expanded.y0, ir.y0) - min(expanded.y1, ir.y1))
            if (ir & expanded).get_area() > 0 or (x_overlap > 10.0 and y_gap <= 65.0) or (y_overlap > 10.0 and x_gap <= 65.0):
                expanded |= ir

        # Snap to dividers if available
        top_divider = max((y for y in h_dividers if y <= expanded.y0 and (expanded.y0 - y) <= 40.0), default=None)
        bottom_divider = min((y for y in h_dividers if y >= expanded.y1 and (y - expanded.y1) <= 40.0), default=None)
        if top_divider is not None:
            expanded.y0 = top_divider + 1.0
        if bottom_divider is not None:
            expanded.y1 = bottom_divider - 1.0

        left_divider = max((x for x in v_dividers if x <= expanded.x0 and (expanded.x0 - x) <= 40.0), default=None)
        right_divider = min((x for x in v_dividers if x >= expanded.x1 and (x - expanded.x1) <= 40.0), default=None)
        if left_divider is not None:
            expanded.x0 = left_divider + 1.0
        if right_divider is not None:
            expanded.x1 = right_divider - 1.0

        # Safety padding
        expanded = fitz.Rect(
            expanded.x0 - config.BOX_PAD * 2, expanded.y0 - config.BOX_PAD * 2,
            expanded.x1 + config.BOX_PAD * 2, expanded.y1 + config.BOX_PAD * 2
        )
        expanded &= page_rect
        if not expanded.is_empty and expanded.get_area() <= (page_rect.get_area() * 0.12):
            consultant_boxes.append(expanded)

    merged = merge(consultant_boxes, iou=0.20)
    from ..core.geometry import get_existing_redactions, is_already_redacted
    existing = get_existing_redactions(page) if config.IGNORE_ALREADY_REDACTED else []
    if existing:
        merged = [b for b in merged if not is_already_redacted(b, existing, threshold=0.85)]
    if stats is not None and merged:
        stats["consultant_blocks"] += len(merged)
    return merged

