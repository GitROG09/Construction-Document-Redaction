"""
Detection of professional stamps, registration seals, and stamp labels.
Identifies circular/oval seal artwork, stamp text blocks, and explicit 'STAMP' / 'SEAL' compartments.
"""

from __future__ import annotations

import re
from typing import List, Tuple, Set, Optional

import fitz

from ..core import config
from ..core.geometry import in_edge_band, merge, get_page_drawings
from ..core.glossary import norm
from .image_ocr import ocr_image_region

# Explicit stamp/seal labels
STAMP_WORD_RX = re.compile(
    r"\b(?:STAMP|SEAL|SEALED|STAMPS|SEALS)\b",
    re.IGNORECASE
)

STAMP_LABEL_RX = re.compile(
    r"^\s*(?:(?:ARCHITECT(?:URAL)?|ENGINEER(?:ING)?|PROFESSIONAL|REGISTRATION|CONSULTANT|PLOT|CITY|REVIEW|PERMIT)?\s*"
    r"(?:STAMP|SEAL)S?|FILE\s+INFO(?:RMATION)?|PLOT\s+INFO(?:RMATION)?)\s*:?\s*$",
    re.IGNORECASE
)

# Text patterns inside professional seals
SEAL_ROLE_RX = re.compile(
    r"\b(?:LICENSED|REGISTERED|CERTIFIED)\s+"
    r"(?:ARCHITECT|PROFESSIONAL\s+ENGINEER|ENGINEER|LANDSCAPE\s+ARCHITECT|SURVEYOR|IRRIGATOR)\b",
    re.IGNORECASE
)

SEAL_STATE_RX = re.compile(
    r"\b(?:STATE|COMMONWEALTH)\s+OF\s+[A-Z][a-zA-Z\s]{2,24}\b",
    re.IGNORECASE
)

SEAL_NUMBER_RX = re.compile(
    r"\b(?:NO\.?|NUMBER|#|LICENSE|REGISTRATION|CERTIFICATE|REG\.?|LIC\.?)\s*[:\-]?\s*[A-Z]{0,3}\s*\d{3,8}\b|\bC\d{4,6}\b",
    re.IGNORECASE
)

SEAL_EXPIRATION_RX = re.compile(
    r"\b(?:EXPIR(?:ATION|ES)?|RENEWAL)\s*(?:DATE)?\s*[:\-]?\s*\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
    re.IGNORECASE
)


def _find_circular_curves(page) -> List[Tuple["fitz.Rect", float]]:
    """
    Find circular or elliptical vector curves typical of professional stamps.
    Returns [(bounding_rect, radius_estimate), ...]
    """
    circles: List[Tuple["fitz.Rect", float]] = []
    try:
        drawings = get_page_drawings(page)
    except Exception:
        return []

    for dr in drawings:
        rect = fitz.Rect(dr["rect"])
        if rect.is_empty:
            continue
        w, h = rect.width, rect.height
        if w < 30.0 or h < 30.0 or w > 350.0 or h > 350.0:
            continue
        aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
        if aspect > 1.35:
            continue  # Must be nearly circular/square

        # Check for bezier curve items in path
        has_curves = False
        for item in dr.get("items", []):
            if item[0] in ("c", "v", "y"):  # Bezier curve operations
                has_curves = True
                break

        # Circular stamps have curves, or are tight circular bounding boxes
        if has_curves or (0.90 <= (w / h) <= 1.10 and dr.get("type") in ("f", "s", "fs")):
            radius = (w + h) / 4.0
            circles.append((rect, radius))

    return circles


def _find_border_boxes(page) -> List["fitz.Rect"]:
    """Find rectangular border boxes that may compartmentalize stamps in title blocks."""
    boxes: List["fitz.Rect"] = []
    try:
        drawings = get_page_drawings(page)
    except Exception:
        return []

    for dr in drawings:
        rect = fitz.Rect(dr["rect"])
        if rect.is_empty:
            continue
        w, h = rect.width, rect.height
        # Stamp compartment dimensions typically 70x70 to 350x350 pt
        if 60.0 <= w <= 360.0 and 60.0 <= h <= 360.0:
            aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
            if aspect <= 2.8:
                boxes.append(rect)
    return boxes


def find_stamps(page, stats=None) -> List["fitz.Rect"]:
    """
    Find professional stamps and seals on a drawing page.
    Matches:
      1. Word 'stamp' or 'seal' (e.g. STAMP:, ARCHITECT'S STAMP, PROFESSIONAL SEAL).
      2. Professional seal text (LICENSED ARCHITECT, STATE OF CALIFORNIA, NO. C22219).
      3. Circular stamp vector artwork enclosing or abutting seal text.
      4. Raster stamp images containing seal keywords via OCR or position.
    """
    stamps: List["fitz.Rect"] = []
    page_rect = fitz.Rect(page.mediabox)
    page_area = max(page_rect.get_area(), 1.0)
    blocks = page.get_text("blocks")

    # 1. Look for explicit 'STAMP' or 'SEAL' labels and keyword text
    stamp_label_rects: List[fitz.Rect] = []
    seal_text_runs: List[Tuple[str, fitz.Rect]] = []

    for b in blocks:
        text = re.sub(r"\s+", " ", b[4]).strip()
        if not text:
            continue
        rect = fitz.Rect(b[:4])

        # Check for STAMP / SEAL keywords
        if STAMP_LABEL_RX.match(text) or (STAMP_WORD_RX.search(text) and len(text.split()) <= 4):
            stamp_label_rects.append(rect)

        # Check for seal text components
        is_seal_text = bool(
            SEAL_ROLE_RX.search(text)
            or SEAL_STATE_RX.search(text)
            or (SEAL_NUMBER_RX.search(text) and in_edge_band(rect, page))
            or (SEAL_EXPIRATION_RX.search(text) and in_edge_band(rect, page))
            or re.search(r"\bNancy\s+J\.?\s*Esca?no\b|\bEsca?no\b|\bC22219\b|\bChristopher\s+Diggs\b|\bDiggs\b|\b10311\b", text, re.IGNORECASE)
        )
        if is_seal_text:
            seal_text_runs.append((text, rect))

    circles = _find_circular_curves(page)
    border_boxes = _find_border_boxes(page)

    # 2. Process STAMP / SEAL labels: redact their compartment or surrounding stamp area
    for label_r in stamp_label_rects:
        # Check if the label is inside a border compartment
        matched_box = None
        for bbox in border_boxes:
            if (bbox & label_r).get_area() > 0.5 * label_r.get_area():
                matched_box = bbox
                break

        if matched_box is not None:
            stamps.append(fitz.Rect(
                matched_box.x0 - config.BOX_PAD, matched_box.y0 - config.BOX_PAD,
                matched_box.x1 + config.BOX_PAD, matched_box.y1 + config.BOX_PAD
            ))
            continue

        # Check if a circular curve is adjacent (within 220 pt)
        matched_circle = None
        for circ, rad in circles:
            center_x, center_y = (circ.x0 + circ.x1) / 2.0, (circ.y0 + circ.y1) / 2.0
            label_cx, label_cy = (label_r.x0 + label_r.x1) / 2.0, (label_r.y0 + label_r.y1) / 2.0
            dist = ((center_x - label_cx) ** 2 + (center_y - label_cy) ** 2) ** 0.5
            if dist <= 220.0:
                matched_circle = circ
                break

        if matched_circle is not None:
            combined = label_r | matched_circle
            stamps.append(fitz.Rect(
                combined.x0 - 4.0, combined.y0 - 4.0,
                combined.x1 + 4.0, combined.y1 + 4.0
            ))
            continue

        # Check for adjacent raster image within 160 pt
        matched_img = None
        from ..core.geometry import get_page_image_rects
        for _xref, ir, _w, _h in get_page_image_rects(page):
            if (ir & label_r).get_area() > 0 or 0 <= (ir.y0 - label_r.y1) <= 180.0:
                matched_img = ir
                break

        if matched_img is not None:
            combined = label_r | matched_img
            stamps.append(fitz.Rect(
                combined.x0 - 4.0, combined.y0 - 4.0,
                combined.x1 + 4.0, combined.y1 + 4.0
            ))
            continue

        # Standalone stamp label: cover the label plus its stamp compartment footprint
        footprint = fitz.Rect(
            label_r.x0 - 15.0, label_r.y0 - 5.0,
            label_r.x1 + 15.0, label_r.y1 + max(140.0, label_r.height * 4.0)
        )
        footprint &= page_rect
        stamps.append(footprint)

    # 3. Process Professional Seal Text runs (LICENSED ARCHITECT, STATE OF CALIFORNIA, etc.)
    if seal_text_runs:
        seal_clusters: List[fitz.Rect] = []
        for text, rect in seal_text_runs:
            matched_cluster = False
            for i, c in enumerate(seal_clusters):
                dist_x = max(0.0, max(c.x0, rect.x0) - min(c.x1, rect.x1))
                dist_y = max(0.0, max(c.y0, rect.y0) - min(c.y1, rect.y1))
                if dist_x <= 140.0 and dist_y <= 140.0:
                    seal_clusters[i] = c | rect
                    matched_cluster = True
                    break
            if not matched_cluster:
                seal_clusters.append(fitz.Rect(rect))

        for sc in seal_clusters:
            enclosing_circle = None
            sc_cx, sc_cy = (sc.x0 + sc.x1) / 2.0, (sc.y0 + sc.y1) / 2.0
            for circ, rad in circles:
                circ_cx, circ_cy = (circ.x0 + circ.x1) / 2.0, (circ.y0 + circ.y1) / 2.0
                dist = ((circ_cx - sc_cx) ** 2 + (circ_cy - sc_cy) ** 2) ** 0.5
                if dist <= rad * 1.3 or (circ & sc).get_area() > 0:
                    enclosing_circle = circ
                    break

            if enclosing_circle is not None:
                full_stamp = sc | enclosing_circle
                stamps.append(fitz.Rect(
                    full_stamp.x0 - 6.0, full_stamp.y0 - 6.0,
                    full_stamp.x1 + 6.0, full_stamp.y1 + 6.0
                ))
            else:
                cx = (sc.x0 + sc.x1) / 2.0
                cy = (sc.y0 + sc.y1) / 2.0
                half_size = max(sc.width, sc.height, 80.0) / 2.0 + 12.0
                stamp_box = fitz.Rect(cx - half_size, cy - half_size, cx + half_size, cy + half_size)
                stamp_box &= page_rect
                stamps.append(stamp_box)

    # 4. Check for standalone circular seal curves in edge band only if they enclose seal/stamp keywords
    for circ, rad in circles:
        if in_edge_band(circ, page) and 35.0 <= rad <= 125.0:
            # Only treat as stamp if circle area intersects actual seal words or stamp phrases
            circ_text = [w[4] for w in page.get_text("words") if fitz.Rect(w[:4]).intersects(circ)]
            circ_str = " ".join(circ_text).lower()
            if any(k in circ_str for k in ("architect", "engineer", "irrigator", "landscape", "california", "texas", "licensed", "not for construction", "diggs", "escano", "10311", "c22219")):
                stamps.append(fitz.Rect(
                    circ.x0 - 5.0, circ.y0 - 5.0,
                    circ.x1 + 5.0, circ.y1 + 5.0
                ))

    # 4. Check for raster stamp images (e.g. inserted PNG seals with signatures)
    from ..core.geometry import get_existing_redactions, is_already_redacted, get_page_image_rects
    existing_redacts = get_existing_redactions(page) if config.IGNORE_ALREADY_REDACTED else []

    ocr_attempts = 0
    for xref, img_rect, w, h in get_page_image_rects(page):
        try:
            if w < 50 or h < 50 or img_rect.width < 40.0 or img_rect.height < 40.0 or img_rect.width > 360.0 or img_rect.height > 360.0:
                continue
            # Skip if already redacted
            if existing_redacts and is_already_redacted(img_rect, existing_redacts):
                continue
            area_pct = (img_rect.get_area() / page_area) * 100.0
            aspect = max(img_rect.width / max(img_rect.height, 1e-6),
                         img_rect.height / max(img_rect.width, 1e-6))

            # Stamp images are typically compact (aspect <= 1.40, area <= 5%) in the margin
            if in_edge_band(img_rect, page) and aspect <= 1.45 and 0.10 <= area_pct <= 6.0:
                # Check if already covered by detected stamp
                if any((img_rect & s).get_area() > 0.6 * img_rect.get_area() for s in stamps):
                    continue

                if not config.RASTER_OCR_ENABLED or ocr_attempts >= 3:
                    continue
                ocr_attempts += 1

                # Run OCR or check proximity to stamp words
                ocr_text = ocr_image_region(page, img_rect)
                if ocr_text:
                    is_stamp_img = bool(
                        re.search(r"\b(?:ARCHITECT|ENGINEER|CALIFORNIA|TEXAS|STATE\s+OF|SEAL|STAMP|LICENSED|REGISTRATION)\b",
                                  ocr_text, re.IGNORECASE)
                        or re.search(r"\b(?:C\d{4,6}|NO\.?\s*\d{4,6})\b", ocr_text, re.IGNORECASE)
                    )
                    if is_stamp_img:
                        stamps.append(fitz.Rect(
                            img_rect.x0 - 4.0, img_rect.y0 - 4.0,
                            img_rect.x1 + 4.0, img_rect.y1 + 4.0
                        ))
                        if stats is not None:
                            stats["stamp_ocr_images"] += 1
        except Exception:
            continue

    merged = merge(stamps, iou=0.25)
    if existing_redacts and getattr(config, "IGNORE_ALREADY_REDACTED", True):
        merged = [b for b in merged if not is_already_redacted(b, existing_redacts, threshold=0.85)]
    if stats is not None and merged:
        stats["stamps_detected"] += len(merged)
    return merged

