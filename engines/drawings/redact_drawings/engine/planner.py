"""
Redaction planning: builds bounding boxes and compiles per-page PagePlan.
"""

from __future__ import annotations

import re
from typing import Sequence

import fitz

from ..core import config
from ..core.models import PagePlan, tokens, lines, span_tokens
from ..core.glossary import norm, protected, semantic_ok, STREET_SUFFIX
from ..core.geometry import merge
from ..detection.detectors import DETECTORS
from ..detection.fields import (
    find_labeled_field_values,
    find_sensitive_field_labels,
    find_stamp_orgs,
    find_map_image_regions,
    find_character_quads,
)
from ..detection.logos import find_logos
from ..detection.stamps import find_stamps
from ..detection.consultants import find_consultant_blocks
from ..detection.tables import find_sensitive_table_cells
from ..detection.hidden import (
    analyze_hidden,
    plan_mask_sanitize,
    trace_term_boxes,
    expand_edge_glyphs,
)


def page_boxes(page, pats, stats, split: bool = False, approved_terms: Sequence[str] = ()):
    limit = page.rect.get_area() * config.MAX_BOX_PCT / 100.0
    forced_limit = page.rect.get_area() * config.FORCED_TERM_MAX_BOX_PCT / 100.0
    forced_terms = {norm(term) for term in config.ALWAYS_REDACT}
    boxes = []
    precise_quads = []
    precise_quad_keys = set()
    street_name_rx = next(
        (rx for cat, _conf, rx in DETECTORS if cat == "street_name"), None)

    def add_precise_quads(quads):
        added = 0
        for quad in quads:
            key = tuple(round(coord, 2)
                        for point in (quad.ul, quad.ur, quad.ll, quad.lr)
                        for coord in (point.x, point.y))
            if key not in precise_quad_keys:
                precise_quad_keys.add(key)
                precise_quads.append(quad)
                added += 1
        stats["street_name_precise_chars"] += added
        return added

    address_cats = {
        "full_address", "street_address", "street_name", "letter_spaced_street", "city_state_zip",
        "pin_code", "suite_line", "suite_lb_line", "firm_registration_number", "labelled_address",
        "address_value", "company_brand", "stamp", "consultant_block",
        "project_name", "project_number", "role_value", "labelled_person", "labelled_company", "company_value",
        "table_manufacturer", "table_contact", "table_person", "table_organization", "table_column_cell",
        "permit_section4", "job_address", "owner_name", "notary_signers",
        "notary_seal_signature", "notary_optional_details", "special_restrictions_signature",
        "signature_line", "signature", "printed_name", "engineer_stamp_signature",
        "dbi_approval_stamp", "tier_assignment", "professional_card"
    }
    project_ids = {
        norm(text) for text, category, _rect in find_labeled_field_values(page)
        if category == "project_number"
    }

    for line_text, ts, sp in lines(tokens(page)):
        if not line_text.strip():
            continue
        for rx in pats:
            for m in rx.finditer(line_text):
                hits = span_tokens(m.span(), ts, sp)
                if not hits:
                    continue
                covered = " ".join(t.text for t in hits)
                is_address_covered = bool(
                    re.search(r"\b(?:\d{5}(?:-\d{4})?|\d{6})\b", covered)
                    or re.search(rf"\b(?:{STREET_SUFFIX})\b", covered, re.I)
                    or re.search(r"\b(?:Suite|Ste|Floor|Unit|Box|PO\s*Box)\b", covered, re.I)
                )
                if (protected(covered) and norm(covered) not in project_ids
                        and not is_address_covered
                        and norm(covered) not in {norm(x) for x in config.ALWAYS_REDACT}):
                    stats["refused_glossary"] += 1
                    continue
                r = fitz.Rect(hits[0].rect)
                for t in hits[1:]:
                    r |= t.rect
                r = fitz.Rect(r.x0 - config.BOX_PAD, r.y0 - config.BOX_PAD,
                              r.x1 + config.BOX_PAD, r.y1 + config.BOX_PAD)

                token_area = sum(t.rect.get_area() for t in hits)
                dx = abs(hits[-1].rect.x0 - hits[0].rect.x0)
                dy = abs(hits[-1].rect.y0 - hits[0].rect.y0)
                is_slanted = len(hits) > 1 and dx >= 8.0 and dy >= 8.0 and (r.get_area() > 1.35 * token_area)

                if is_slanted:
                    quads = find_character_quads(page, covered.strip(), r)
                    if quads:
                        add_precise_quads(quads)
                        continue
                    box_limit = forced_limit if norm(covered) in forced_terms else limit
                    for t in hits:
                        tb = fitz.Rect(t.rect.x0 - config.BOX_PAD, t.rect.y0 - config.BOX_PAD,
                                       t.rect.x1 + config.BOX_PAD, t.rect.y1 + config.BOX_PAD)
                        if not tb.is_empty and not tb.is_infinite and tb.get_area() <= box_limit:
                            boxes.append(tb)
                    continue

                box_limit = forced_limit if norm(covered) in forced_terms else limit
                if r.is_empty or r.is_infinite or r.get_area() > box_limit:
                    stats["refused_area"] += 1
                    continue
                boxes.append(r)

    # ---- detector pass -------------------------------------------------
    if config.DETECTOR_PASS:
        for line_text, ts, sp in lines(tokens(page)):
            if not line_text.strip():
                continue
            for cat, conf, rx in DETECTORS:
                if conf != "high" or cat not in config.AUTO_CATEGORIES:
                    continue
                for m in rx.finditer(line_text):
                    val = m.group(1) if (m.lastindex and m.group(1)) else m.group(0)
                    is_address_cat = cat in address_cats
                    if (protected(val) and norm(val) not in project_ids and not is_address_cat) or not semantic_ok(val, cat, line_text):
                        continue
                    hits = span_tokens(m.span(), ts, sp)
                    if not hits:
                        continue
                    covered_str = " ".join(t.text for t in hits)
                    if protected(covered_str) and not is_address_cat:
                        continue

                    r = fitz.Rect(hits[0].rect)
                    for t in hits[1:]:
                        r |= t.rect
                    r = fitz.Rect(r.x0 - config.BOX_PAD, r.y0 - config.BOX_PAD,
                                  r.x1 + config.BOX_PAD, r.y1 + config.BOX_PAD)

                    token_area = sum(t.rect.get_area() for t in hits)
                    dx = abs(hits[-1].rect.x0 - hits[0].rect.x0)
                    dy = abs(hits[-1].rect.y0 - hits[0].rect.y0)
                    is_slanted = len(hits) > 1 and dx >= 8.0 and dy >= 8.0 and (r.get_area() > 1.35 * token_area)

                    if is_slanted:
                        quads = (find_character_quads(page, val, r) or
                                 find_character_quads(page, m.group(0), r))
                        if quads:
                            add_precise_quads(quads)
                            stats["detector_pass"] += 1
                            continue
                        for t in hits:
                            tb = fitz.Rect(t.rect.x0 - config.BOX_PAD, t.rect.y0 - config.BOX_PAD,
                                           t.rect.x1 + config.BOX_PAD, t.rect.y1 + config.BOX_PAD)
                            if tb.get_area() <= limit:
                                boxes.append(tb)
                        stats["detector_pass"] += 1
                        continue

                    # If brand or corporate name, unify with adjacent logo artwork
                    if cat == "company_brand":
                        from ..core.geometry import get_page_drawings, get_page_image_rects
                        for dr in get_page_drawings(page):
                            dr_r = fitz.Rect(dr["rect"])
                            if not dr_r.is_empty and 5.0 <= dr_r.width <= 250.0 and 5.0 <= dr_r.height <= 250.0:
                                if (dr_r & r).get_area() > 0 or (abs(dr_r.x0 - r.x0) <= 60.0 and 0 <= (r.y0 - dr_r.y1) <= 60.0):
                                    r |= dr_r
                        for _xref, ir, _w, _h in get_page_image_rects(page):
                            if 5.0 <= ir.width <= 250.0 and 5.0 <= ir.height <= 250.0:
                                if (ir & r).get_area() > 0 or (abs(ir.x0 - r.x0) <= 60.0 and 0 <= (r.y0 - ir.y1) <= 60.0):
                                    r |= ir

                    if r.get_area() <= limit:
                        boxes.append(r)
                        stats["detector_pass"] += 1

    # ---- fixed regions -------------------------------------------------
    w, h = page.mediabox.width, page.mediabox.height
    for fx0, fy0, fx1, fy1 in config.REGION_RULES:
        boxes.append(fitz.Rect(fx0 * w, fy0 * h, fx1 * w, fy1 * h))

    for _text, _category, rect in find_labeled_field_values(page):
        if rect.get_area() <= limit:
            boxes.append(rect)
        else:
            stats["refused_area"] += 1
    boxes.extend(find_sensitive_field_labels(page))
    for _t, rect in find_stamp_orgs(page):
        r = fitz.Rect(rect.x0 - config.BOX_PAD, rect.y0 - config.BOX_PAD,
                      rect.x1 + config.BOX_PAD, rect.y1 + config.BOX_PAD)
        if r.get_area() <= limit:
            boxes.append(r)
            stats["stamp_orgs"] += 1
        else:
            stats["refused_area"] += 1

    # ---- sensitive table & schedule columns ----------------------------
    table_boxes, _ = find_sensitive_table_cells(page)
    for tb in table_boxes:
        if tb.get_area() <= limit:
            boxes.append(tb)
            stats["table_column_boxes"] += 1
        else:
            stats["refused_area"] += 1

    # ---- approved raster image terms from review sheet -----------------
    image_term_rx = re.compile(
        r"^(?:RASTER_LOGO|MAP_IMAGE):\s*(?:p(\d+)\s*)?\[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]",
        re.IGNORECASE)
    w, h = page.mediabox.width, page.mediabox.height
    for term in approved_terms:
        m = image_term_rx.match(term.strip())
        if m:
            target_pno = int(m.group(1)) if m.group(1) else None
            if target_pno is None or target_pno == page.number + 1:
                fx0, fy0, fx1, fy1 = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
                r = fitz.Rect(fx0 * w, fy0 * h, fx1 * w, fy1 * h)
                boxes.append(r)
                stats["logo_raster"] += 1

    # ---- consultant blocks (unifying JJA, logos, disciplines, addresses) --
    consultant_boxes = find_consultant_blocks(page, stats)
    boxes.extend(consultant_boxes)
    boxes = merge(boxes)

    # ---- logos, stamps, consultant art & maps --------------------------
    art = list(find_logos(page, stats))
    art.extend(consultant_boxes)
    stamps = find_stamps(page, stats)
    art.extend(stamps)
    map_regions = find_map_image_regions(page)
    art.extend(map_regions)
    stats["map_regions"] += len(map_regions)

    # ---- embedded forms, notaries, signatures, and licensing cards -----
    from ..detection.forms_and_notaries import (
        find_embedded_forms_and_notaries,
        find_native_licensing_and_signatures,
    )
    for f_rect, _cat, _desc in find_embedded_forms_and_notaries(page):
        art.append(f_rect)
        stats["forms_and_notaries"] = stats.get("forms_and_notaries", 0) + 1
    for n_rect, _cat, _desc in find_native_licensing_and_signatures(page):
        art.append(n_rect)
        stats["licensing_and_signatures"] = stats.get("licensing_and_signatures", 0) + 1

    if getattr(config, "IGNORE_ALREADY_REDACTED", True):
        from ..core.geometry import get_existing_redactions, is_already_redacted
        existing = get_existing_redactions(page)
        if existing:
            boxes = [b for b in boxes if not is_already_redacted(b, existing, threshold=0.85)]
            art = [a for a in art if not is_already_redacted(a, existing, threshold=0.85)]

    if split:
        return merge(boxes, iou=0.3), merge(art, iou=0.3), precise_quads
    return merge(boxes + art, iou=0.3) + precise_quads


def plan_page(page, pats, stats, approved_terms: Sequence[str] = ()) -> PagePlan:
    plan = PagePlan()
    text, art, quads = page_boxes(page, pats, stats, split=True, approved_terms=approved_terms)
    text = list(text)
    art = list(art)

    glyphs = []
    try:
        hp = analyze_hidden(page)
        glyphs = hp.glyphs_all
        plan.hidden = list(hp.boxes)
        stats["hidden_glyphs"] += hp.cover_glyphs
        stats["offpage_glyphs"] += hp.offpage_glyphs
        stats["invisible_glyphs"] += hp.invisible_glyphs
        if config.HIDDEN_CLEANUP:
            plan.masks = plan_mask_sanitize(page, hp.vector_covers)
            stats["masks_sanitized"] += len(plan.masks)
            fills, deletes = trace_term_boxes(page, pats)
            text.extend(fills)
            plan.hidden.extend(deletes)
            stats["trace_term_boxes"] += len(fills) + len(deletes)
    except Exception as exc:
        stats["hidden_errors"] += 1
        print(f"  ! page {page.number + 1}: hidden-content analysis failed: {exc}")

    text = merge(text, iou=0.6) if text else []
    if config.EDGE_GLYPH_EXPAND and glyphs:
        extra = expand_edge_glyphs(text + art, glyphs)
        stats["edge_glyphs"] += len(extra)
        text.extend(extra)

    if getattr(config, "IGNORE_ALREADY_REDACTED", True):
        from ..core.geometry import get_existing_redactions, is_already_redacted
        existing = get_existing_redactions(page)
        if existing:
            text = [t for t in text if not is_already_redacted(t, existing, threshold=0.85)]
            art = [a for a in art if not is_already_redacted(a, existing, threshold=0.85)]

    plan.text, plan.art, plan.quads = text, art, list(quads)
    total = len(plan.text) + len(plan.art) + len(plan.quads)
    if total > config.MAX_BOXES_PER_PAGE:
        stats["truncated_pages"] += 1
        print(f"  ! page {page.number + 1}: {total} boxes exceeds MAX_BOXES_PER_PAGE "
              f"({config.MAX_BOXES_PER_PAGE}); the excess is NOT redacted")
        room = config.MAX_BOXES_PER_PAGE
        plan.quads = plan.quads[:room]
        room -= len(plan.quads)
        plan.art = plan.art[:max(room, 0)]
        room -= len(plan.art)
        plan.text = plan.text[:max(room, 0)]
    return plan

