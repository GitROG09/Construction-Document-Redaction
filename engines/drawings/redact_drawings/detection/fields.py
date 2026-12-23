"""
Extraction of title-block labeled fields, stamps, character quads, and map regions.
"""

from __future__ import annotations

import re
from typing import List, Tuple, Set

import fitz

from ..core import config
from ..core.glossary import norm, protected, CO_STRONG, CO_SOFT, PROTECTED
from ..core.geometry import (
    in_edge_band,
    _text_runs,
    merge,
    is_titleblock_vocab,
    looks_like_data,
)

_LEARNED_ORGS: Set[str] = set()

STAMP_LABEL_RX = re.compile(
    r"^\s*(?:FILE\s+INFO(?:RMATION)?|PLOT\s+(?:STAMP|INFO(?:RMATION)?))\s*:?\s*$",
    re.IGNORECASE)
_ORG_SUFFIX_STRIP = re.compile(rf",?\s+(?:{CO_STRONG})\.?\s*$", re.IGNORECASE)


def get_learned_orgs() -> Set[str]:
    return set(_LEARNED_ORGS)


def restore_learned_orgs(orgs: Set[str]) -> None:
    _LEARNED_ORGS.clear()
    _LEARNED_ORGS.update(orgs)


# Regex patterns for title block labels and inline key-value pairs
FIELD_ROLE_PREFIXES = (
    r"DESIGNED\s+BY|DESINGED\s+BY|DESIGN\s+BY|DSGN\s+BY|DESIGN|"
    r"DRAWN\s+BY|DRAWN|DWN\s+BY|DWN|DRWN\s+BY|"
    r"CHECKED\s+BY|CHECKED|CHK\s+BY|CHK|CHECKER|CHKD\s+BY|"
    r"APPROVED\s+BY|APPROVED|APPR\s+BY|APPR|APP\s+BY|"
    r"REVIEWED\s+BY|REVIEWED|REV\s+BY|REVR|"
    r"DRAFTED\s+BY|DRAFTED|DFT\s+BY|"
    r"CAD\s+BY|CADD\s+BY|BIM\s+BY|MODELLED\s+BY|MODELED\s+BY|"
    r"PROJECT\s+LEAD|PROJECT\s+MANAGER|PROJECT\s+ARCHITECT|PROJECT\s+DIRECTOR|PROJECT\s+ENGINEER|"
    r"LEAD\s+ARCHITECT|LEAD\s+ENGINEER|ARCHITECT(?:\s+OF\s+RECORD)?|ENGINEER(?:\s+OF\s+RECORD)?|AOR|EOR|"
    r"PRINCIPAL\s+IN\s+CHARGE|PARTNER\s+IN\s+CHARGE|PIC|PRINCIPAL|PARTNER|"
    r"AUTHOR|PREPARED\s+BY|SUBMITTED\s+BY|ISSUED\s+BY|SEALED\s+BY|SIGNED\s+BY|"
    r"REGISTRANT'?S?\s+NAME|CONTACT|ATTN|ATTENTION"
)

FIELD_COMPANY_PREFIXES = (
    r"ARCHITECTS?|ASSOCIATE\s+ARCHITECT|EXECUTIVE\s+ARCHITECT|"
    r"ENGINEERS?|CONSULTING\s+ENGINEER|STRUCTURAL\s+ENGINEER|CIVIL\s+ENGINEER|MEP\s+ENGINEER|"
    r"CONSULTANTS?|PROJECT\s+CONSULTANTS?|"
    r"OWNER(?:\s+PROJECT\s+MANAGER)?|OWNER'?S?\s+REP(?:RESENTATIVE)?|"
    r"CLIENT|TENANT|DEVELOPER|LANDLORD|AGENCY|AUTHORITY|"
    r"CONTRACTOR|GENERAL\s+CONTRACTOR|BUILDER|CONSTRUCTION\s+MANAGER|CM|"
    r"INTERIOR\s+DESIGN|LANDSCAPE\s+ARCHITECT|SURVEYOR|GEOTECHNICAL|"
    r"FIRM|COMPANY|ORGANIZATION"
)

FIELD_PROJECT_ID_PREFIXES = (
    r"JOB\s*(?:NO\.?|NUMBER|ID|#)|PROJECT\s*(?:NO\.?|NUMBER|ID|#)|"
    r"COMM(?:ISSION)?\s*(?:NO\.?|NUMBER|ID|#)|ORDER\s*(?:NO\.?|NUMBER|ID|#)|"
    r"CONTRACT\s*(?:NO\.?|NUMBER|ID|#)|FILE\s*(?:NO\.?|NUMBER|ID|#)"
)

FIELD_PROJECT_NAME_PREFIXES = (
    r"PROJECT\s+NAME|PROJECT\s+TITLE|PROJECT\s+DESC(?:RIPTION)?|"
    r"PROJECT\s+IDENTIFICATION|PROJECT|BUILDING\s+NAME|FACILITY\s+NAME"
)


def find_labeled_field_values(page) -> List[Tuple[str, str, "fitz.Rect"]]:
    """Find project IDs, project names, person roles/initials, and company values."""
    labels = []
    results = []

    project_num_label = re.compile(rf"^(?:{FIELD_PROJECT_ID_PREFIXES})\s*[:\-]*$", re.IGNORECASE)
    project_name_label = re.compile(rf"^(?:{FIELD_PROJECT_NAME_PREFIXES})\s*[:\-]*$", re.IGNORECASE)
    role_label = re.compile(rf"^(?:{FIELD_ROLE_PREFIXES})\s*[:\-]*$", re.IGNORECASE)
    company_label = re.compile(rf"^(?:{FIELD_COMPANY_PREFIXES})\s*[:\-]*$", re.IGNORECASE)
    address_label = re.compile(
        r"^(?:PROJECT\s+ADDRESS|SITE\s+ADDRESS|PROPERTY\s+ADDRESS|BUILDING\s+ADDRESS|"
        r"PROJECT\s+LOCATION|SITE\s+LOCATION|MAILING\s+ADDRESS|OFFICE\s+ADDRESS|ADDRESS|LOCATION)"
        r"\s*[:\-]*$", re.IGNORECASE)

    inline_project_num = re.compile(rf"^(?:{FIELD_PROJECT_ID_PREFIXES})\s*[:\-]\s*(.{{3,60}})$", re.IGNORECASE)
    inline_project_name = re.compile(rf"^(?:{FIELD_PROJECT_NAME_PREFIXES})\s*[:\-]\s*(.{{3,120}})$", re.IGNORECASE)
    inline_role = re.compile(rf"^(?:{FIELD_ROLE_PREFIXES})\s*[:\-]?\s*(.{{1,80}})$", re.IGNORECASE)
    inline_company = re.compile(rf"^(?:{FIELD_COMPANY_PREFIXES})\s*[:\-]\s*(.{{2,80}})$", re.IGNORECASE)
    inline_address = re.compile(
        r"^(?:PROJECT\s+ADDRESS|SITE\s+ADDRESS|PROPERTY\s+ADDRESS|BUILDING\s+ADDRESS|"
        r"PROJECT\s+LOCATION|SITE\s+LOCATION|MAILING\s+ADDRESS|OFFICE\s+ADDRESS|ADDRESS|LOCATION)"
        r"\s*[:\-]\s*(.{3,150})$", re.IGNORECASE)

    def valid_value(text: str, category: str) -> bool:
        text = text.strip()
        if not text or text.lower() in {"n/a", "none", "no", "rev", "date", "scale", "sheet"}:
            return False

        if category == "address_value":
            if len(text) < 4:
                return False
            words = re.findall(r"[A-Za-z]+", text.lower())
            if words and all(w in PROTECTED for w in words):
                return False
            return True

        if category == "project_number":
            return bool(re.fullmatch(
                r"(?=[A-Z0-9#.\-]{3,24}$)(?=.*[\d#.\-])[A-Z0-9][A-Z0-9#.\-]*",
                text, re.IGNORECASE))

        if category == "project_name":
            if len(text) < 3 or text.endswith(":"):
                return False
            return not bool(re.fullmatch(r"[\d\s'\"/:.\-x\u00d7]+", text))

        if category == "company_value":
            if len(text) < 2 or text.endswith(":"):
                return False
            words = re.findall(r"[A-Za-z]+", text.lower())
            if words and all(w in PROTECTED for w in words):
                return False
            return True

        # category == "role_value": initials (e.g. ABC, JRS, JD, J.D.) or full name
        if re.fullmatch(r"[A-Z0-9]{1,6}|[A-Z]\.(?:[A-Z]\.)+", text, re.IGNORECASE):
            return True
        if len(text) < 2 or text.endswith(":"):
            return False
        words = re.findall(r"[A-Za-z]+", text.lower())
        if any(word in PROTECTED for word in words):
            return False
        return bool(re.fullmatch(
            r"[A-Z][A-Za-z0-9.'\-]+(?:\s+[A-Z][A-Za-z0-9.'\-]+){1,3}", text, re.IGNORECASE))

    # 1. Check line-by-line in blocks for inline key-value pairs
    for block in page.get_text("blocks"):
        block_rect = fitz.Rect(block[:4])
        lines = [re.sub(r"\s+", " ", l).strip() for l in block[4].splitlines() if l.strip()]

        for i, line_text in enumerate(lines):
            # 1. Check if line is a standalone label first
            cat = None
            if project_num_label.fullmatch(line_text):
                cat = "project_number"
            elif project_name_label.fullmatch(line_text):
                cat = "project_name"
            elif role_label.fullmatch(line_text):
                cat = "role_value"
            elif company_label.fullmatch(line_text):
                cat = "company_value"
            elif address_label.fullmatch(line_text):
                cat = "address_value"

            if cat:
                # Check if the subsequent line in the same block is the value
                if i + 1 < len(lines):
                    next_val = lines[i + 1]
                    if valid_value(next_val, cat):
                        val_rects = page.search_for(next_val, clip=block_rect) or page.search_for(next_val)
                        if val_rects:
                            vr = val_rects[0]
                            results.append((next_val, cat, fitz.Rect(
                                vr.x0 - config.BOX_PAD, vr.y0 - config.BOX_PAD,
                                vr.x1 + config.BOX_PAD, vr.y1 + config.BOX_PAD)))
                            continue
                # Standalone label to be paired with adjacent cells/blocks
                labels.append((block_rect, cat))
                continue

            # 2. Check inline label + value on the same line
            m_proj_num = inline_project_num.fullmatch(line_text)
            m_proj_name = inline_project_name.fullmatch(line_text)
            m_role = inline_role.fullmatch(line_text)
            m_comp = inline_company.fullmatch(line_text)
            m_addr = inline_address.fullmatch(line_text)

            match = m_proj_num or m_proj_name or m_role or m_comp or m_addr
            if match:
                value = match.group(1).strip()
                if m_proj_num:
                    category = "project_number"
                elif m_proj_name:
                    category = "project_name"
                elif m_comp:
                    category = "company_value"
                elif m_addr:
                    category = "address_value"
                else:
                    category = "role_value"

                if not valid_value(value, category):
                    continue

                value_rects = page.search_for(value, clip=block_rect) or page.search_for(value)
                if value_rects:
                    rect = value_rects[0]
                    results.append((value, category, fitz.Rect(
                        rect.x0 - config.BOX_PAD, rect.y0 - config.BOX_PAD,
                        rect.x1 + config.BOX_PAD, rect.y1 + config.BOX_PAD)))

    # 2. Check adjacent cells / blocks for standalone labels
    blocks = []
    for block in page.get_text("blocks"):
        text = re.sub(r"\s+", " ", block[4]).strip()
        if text:
            blocks.append((fitz.Rect(block[:4]), text))

    for label, category in labels:
        candidates = []
        for rect, text in blocks:
            if rect == label or len(text) > 120:
                continue
            if not valid_value(text, category):
                continue
            if (project_num_label.fullmatch(text) or project_name_label.fullmatch(text) or
                    role_label.fullmatch(text) or company_label.fullmatch(text)):
                continue

            # Check horizontal neighbor (adjacent table column)
            vertical_overlap = max(0.0, min(label.y1, rect.y1) - max(label.y0, rect.y0))
            vertical_ratio = vertical_overlap / max(min(label.height, rect.height), 1.0)
            horizontal_gap = rect.x0 - label.x1
            if -2 <= horizontal_gap <= max(140.0, label.height * 5.0) and vertical_ratio >= 0.30:
                candidates.append((horizontal_gap, rect, text))
                continue

            # Check vertical neighbor (stacked cell below label)
            horizontal_overlap = max(0.0, min(label.x1, rect.x1) - max(label.x0, rect.x0))
            horizontal_ratio = horizontal_overlap / max(min(label.width, rect.width), 1.0)
            vertical_gap = rect.y0 - label.y1
            if -2 <= vertical_gap <= max(64.0, label.width * 1.5) and horizontal_ratio >= 0.30:
                candidates.append((vertical_gap, rect, text))
                continue

            # Stacked cell above label
            vertical_gap = label.y0 - rect.y1
            if -2 <= vertical_gap <= max(64.0, label.width * 1.5) and horizontal_ratio >= 0.30:
                candidates.append((vertical_gap, rect, text))

        if candidates:
            _gap, rect, text = min(candidates, key=lambda item: item[0])
            results.append((text, category, fitz.Rect(
                rect.x0 - config.BOX_PAD, rect.y0 - config.BOX_PAD,
                rect.x1 + config.BOX_PAD, rect.y1 + config.BOX_PAD)))

    return results


def find_sensitive_field_labels(page) -> List["fitz.Rect"]:
    """Locate and return exact rects for sensitive field labels so the label itself is redacted."""
    labels_pattern = re.compile(
        rf"^(?:{FIELD_PROJECT_ID_PREFIXES}|{FIELD_PROJECT_NAME_PREFIXES}|"
        rf"{FIELD_ROLE_PREFIXES}|{FIELD_COMPANY_PREFIXES}|"
        r"PROJECT\s+ADDRESS|SITE\s+ADDRESS|PROPERTY\s+ADDRESS|BUILDING\s+ADDRESS|"
        r"PROJECT\s+LOCATION|SITE\s+LOCATION|MAILING\s+ADDRESS|OFFICE\s+ADDRESS|ADDRESS)\b",
        re.IGNORECASE)

    out_rects: List[fitz.Rect] = []
    for block in page.get_text("blocks"):
        block_rect = fitz.Rect(block[:4])
        for line in block[4].splitlines():
            line_str = re.sub(r"\s+", " ", line).strip()
            m = labels_pattern.search(line_str)
            if m:
                matched_label = m.group(0).strip(" :")
                if len(matched_label) >= 3:
                    hits = page.search_for(matched_label, clip=block_rect) or page.search_for(matched_label)
                    for h in hits:
                        out_rects.append(fitz.Rect(
                            h.x0 - config.BOX_PAD, h.y0 - config.BOX_PAD,
                            h.x1 + config.BOX_PAD, h.y1 + config.BOX_PAD))
    return out_rects


def find_stamp_orgs(page) -> List[Tuple[str, "fitz.Rect"]]:
    """Firm names printed in the same margin column / row as a stamp label."""
    if not config.STAMP_ORG_DETECTION:
        return []
    runs = _text_runs(page)
    labels = [r for t, r in runs if STAMP_LABEL_RX.match(t.strip())]
    if not labels:
        return []
    suffix_rx = re.compile(rf"\b(?:{CO_STRONG}|{CO_SOFT})\b", re.IGNORECASE)
    out: List[Tuple[str, "fitz.Rect"]] = []
    seen = set()
    for lab in labels:
        vertical = lab.height > lab.width
        for text, r in runs:
            t = text.strip()
            if r == lab or STAMP_LABEL_RX.match(t) or not in_edge_band(r, page):
                continue
            if (r.height > r.width) != vertical:
                continue
            if vertical:
                overlap, span = min(lab.x1, r.x1) - max(lab.x0, r.x0), min(lab.width, r.width)
            else:
                overlap, span = min(lab.y1, r.y1) - max(lab.y0, r.y0), min(lab.height, r.height)
            if span <= 0 or overlap < 0.5 * span:
                continue
            if (len(re.findall(r"[A-Za-z]", t)) < 3 or len(t) > config.STAMP_MAX_CHARS
                    or looks_like_data(t)):
                continue
            if not suffix_rx.search(t) and (is_titleblock_vocab(t) or protected(t)):
                continue
            key = (norm(t), tuple(round(v) for v in r))
            if key not in seen:
                seen.add(key)
                out.append((t, r))
    return out


def learn_org_names(doc) -> List[str]:
    """Firm names found in plot stamps anywhere in this document (+ without suffix)."""
    names = set()
    if not config.STAMP_ORG_DETECTION:
        return []
    for page in doc:
        for t, _r in find_stamp_orgs(page):
            names.add(t.strip(" ,"))
            core = _ORG_SUFFIX_STRIP.sub("", t).strip(" ,.")
            if core != t and len(core.replace(" ", "")) >= 4 and not protected(core):
                names.add(core)
    _LEARNED_ORGS.update(names)
    return sorted(names)


def find_map_image_regions(page) -> List["fitz.Rect"]:
    """Locate embedded map images immediately following map labels."""
    images = []
    for image in page.get_images(full=True):
        images.extend(fitz.Rect(rect) for rect in page.get_image_rects(image[0]))

    regions = []
    map_label = re.compile(r"\b(?:LOCATION|AREA|VICINITY|SITE)\s+MAP\b", re.IGNORECASE)
    max_gap = max(64.0, page.mediabox.height * 0.05)
    for block in page.get_text("blocks"):
        text = re.sub(r"\s+", " ", block[4]).strip()
        if not map_label.search(text):
            continue
        label = fitz.Rect(block[:4])
        candidates = []
        for image in images:
            overlap = max(0.0, min(label.x1, image.x1) - max(label.x0, image.x0))
            overlap_ratio = overlap / max(min(label.width, image.width), 1.0)
            gap = image.y0 - label.y1
            if 0 <= gap <= max_gap and overlap_ratio >= 0.5:
                candidates.append((gap, image))
        if candidates:
            _gap, image = min(candidates, key=lambda item: item[0])
            regions.append(fitz.Rect(label.x0 - config.BOX_PAD, label.y0 - config.BOX_PAD,
                                     label.x1 + config.BOX_PAD, label.y1 + config.BOX_PAD))
            regions.append(image)
    return merge(regions, iou=0.3)


def find_character_quads(page, text: str, region: "fitz.Rect") -> List["fitz.Quad"]:
    """Return precise glyph quads for matching text inside a target region."""
    if not text or not text.strip():
        return []

    words = text.strip().split()
    if not words:
        return []
    target = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)
    quads = []
    rawdict = getattr(page, "_cached_rawdict", None)
    if rawdict is None:
        try:
            rawdict = page.get_text("rawdict")
            page._cached_rawdict = rawdict
        except Exception:
            return []

    for block in rawdict.get("blocks", []):
        for line in block.get("lines", []):
            glyphs = [
                (char, span)
                for span in line.get("spans", [])
                for char in span.get("chars", [])
            ]
            line_text = "".join(char["c"] for char, _span in glyphs)
            for match in target.finditer(line_text):
                selected = glyphs[match.start():match.end()]
                matched_rect = fitz.Rect()
                for char, _span in selected:
                    if not char["c"].isspace():
                        matched_rect |= fitz.Rect(char["bbox"])
                if matched_rect.is_empty or not matched_rect.intersects(region):
                    continue
                for char, span in selected:
                    if not char["c"].isspace():
                        quads.append(
                            fitz.recover_char_quad(line["dir"], span, char))
    return quads

