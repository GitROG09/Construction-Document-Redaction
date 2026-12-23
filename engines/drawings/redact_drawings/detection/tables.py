"""
Table and schedule column detection and extraction.
Detects tables/schedules containing sensitive column headers (Manufacturer, Contact,
Vendor, Supplier, Rep, Person, Phone, Email, Organization, etc.) and extracts
cell bounding boxes and text entries for redaction.
Supports both bordered tables (via PyMuPDF find_tables) and borderless/text-aligned schedules.
"""

from __future__ import annotations

import re
from typing import List, Tuple, Set, Optional, Dict
import fitz

from ..core import config
from ..core.glossary import norm, protected

# Column headers indicating manufacturers, vendors, or suppliers
MFR_COLUMN_RX = re.compile(
    r"\b(?:MANUFACTURER[S]?|MFR[S]?\.?|MFG\.?|VENDOR[S]?|SUPPLIER[S]?|"
    r"DISTRIBUTOR[S]?|SOURCE[S]?|FABRICATOR[S]?|MAKE|BRAND)\b",
    re.IGNORECASE
)

# Column headers indicating contacts, reps, or agents
CONTACT_COLUMN_RX = re.compile(
    r"\b(?:CONTACT[S]?|CONTACT\s+PERSON|REPRESENTATIVE[S]?|REP[S]?\.?|"
    r"SALES\s+REP|LOCAL\s+REP|FACTORY\s+REP|AGENT[S]?|DEALER[S]?)\b",
    re.IGNORECASE
)

# Column headers indicating person names or responsibilities
PERSON_COLUMN_RX = re.compile(
    r"\b(?:PERSON|PERSONS|ATTN\.?|ATTENTION|"
    r"(?:PERSON|CONTACT|INDIVIDUAL|AUTHOR|REVIEWER|CHECKER|APPROVER|DESIGNER|DRAWER|OWNER|CLIENT|ENGINEER|ARCHITECT)\s+NAME|"
    r"PREPARED\s+BY|DRAWN\s+BY|CHECKED\s+BY|REVIEWED\s+BY|APPROVED\s+BY|DESIGNED\s+BY)\b",
    re.IGNORECASE
)

# Reject architectural drawing/sheet/room name headers
NON_PERSON_NAME_RX = re.compile(
    r"\b(?:SHEET|DWG|DRAWING|ROOM|SPACE|PANEL|DEVICE|TAG|SYMBOL|VIEW|FAMILY|TYPE|ITEM|FILE|PROJECT|SYSTEM|EQUIPMENT)\s+NAME[S]?\b",
    re.IGNORECASE
)

# Column headers indicating organization / firm / consultant
ORG_COLUMN_RX = re.compile(
    r"\b(?:ORGANIZATION[S]?|ORG\.?|COMPANY|COMPANIES|FIRM[S]?|AGENCY|"
    r"CONSULTANT[S]?|CONTRACTOR[S]?|SUB[\s\-]?CONTRACTOR[S]?)\b",
    re.IGNORECASE
)

# Column headers indicating contact details
CONTACT_DETAILS_COLUMN_RX = re.compile(
    r"\b(?:PHONE|TELEPHONE|TEL\.?|MOBILE|CELL|FAX|EMAIL|E-MAIL|WEBSITE|WEB|URL)\b",
    re.IGNORECASE
)

# Master regex matching any sensitive column header
SENSITIVE_COLUMN_HEADER_RX = re.compile(
    r"\b(?:"
    r"MANUFACTURER[S]?|MFR[S]?\.?|MFG\.?|VENDOR[S]?|SUPPLIER[S]?|DISTRIBUTOR[S]?|SOURCE[S]?|FABRICATOR[S]?|MAKE|BRAND|"
    r"CONTACT[S]?|CONTACT\s+PERSON|REPRESENTATIVE[S]?|REP[S]?\.?|SALES\s+REP|LOCAL\s+REP|FACTORY\s+REP|AGENT[S]?|DEALER[S]?|"
    r"PERSON|PERSONS|ATTN\.?|ATTENTION|"
    r"(?:PERSON|CONTACT|INDIVIDUAL|AUTHOR|REVIEWER|CHECKER|APPROVER|DESIGNER|DRAWER|OWNER|CLIENT|ENGINEER|ARCHITECT)\s+NAME|"
    r"PREPARED\s+BY|DRAWN\s+BY|CHECKED\s+BY|REVIEWED\s+BY|APPROVED\s+BY|DESIGNED\s+BY|"
    r"ORGANIZATION[S]?|ORG\.?|COMPANY|COMPANIES|FIRM[S]?|AGENCY|CONSULTANT[S]?|CONTRACTOR[S]?|SUB[\s\-]?CONTRACTOR[S]?|"
    r"PHONE|TELEPHONE|TEL\.?|MOBILE|CELL|FAX|EMAIL|E-MAIL|WEBSITE|WEB|URL"
    r")\b",
    re.IGNORECASE
)

# Borderless schedule header regex (requires explicit supplier/rep/role column, rejecting general notes)
BORDERLESS_SCHEDULE_HEADER_RX = re.compile(
    r"\b(?:"
    r"MANUFACTURER[S]?|MFR[S]?\.?|MFG\.?|VENDOR[S]?|SUPPLIER[S]?|DISTRIBUTOR[S]?|SOURCE[S]?|FABRICATOR[S]?|MAKE|BRAND|"
    r"CONTACT\s+PERSON|REPRESENTATIVE[S]?|SALES\s+REP|LOCAL\s+REP|FACTORY\s+REP|REP\s*&|"
    r"(?:PERSON|CONTACT|INDIVIDUAL|AUTHOR|REVIEWER|CHECKER|APPROVER|DESIGNER|DRAWER|OWNER|CLIENT|ENGINEER|ARCHITECT)\s+NAME|"
    r"PREPARED\s+BY|DRAWN\s+BY|CHECKED\s+BY|REVIEWED\s+BY|APPROVED\s+BY|DESIGNED\s+BY|"
    r"(?:CONSULTANT|CONTRACTOR|COMPANY|FIRM)\s+NAME"
    r")\b",
    re.IGNORECASE
)


def classify_column(col_name: str) -> Optional[str]:
    """Assign appropriate category based on the column header text, or None if benign."""
    if NON_PERSON_NAME_RX.search(col_name):
        return None
    if MFR_COLUMN_RX.search(col_name):
        return "table_manufacturer"
    if CONTACT_COLUMN_RX.search(col_name) or CONTACT_DETAILS_COLUMN_RX.search(col_name):
        return "table_contact"
    if PERSON_COLUMN_RX.search(col_name):
        return "table_person"
    if ORG_COLUMN_RX.search(col_name):
        return "table_organization"
    if re.search(r"^\s*NAME[S]?\s*$", col_name, re.IGNORECASE):
        return "table_person"
    return "table_column_cell"


def find_sensitive_table_cells(
    page: "fitz.Page"
) -> Tuple[List["fitz.Rect"], List[Tuple[str, str, "fitz.Rect"]]]:
    """
    Detect tables and schedules on page and extract:
      (redact_boxes, candidates)
    where:
      - redact_boxes: List[fitz.Rect] of cell/column regions to be redacted
      - candidates: List[Tuple[cell_text, category, cell_rect]] for review/audit tracking
    """
    if not getattr(config, "TABLE_DETECTION_ENABLED", True):
        return [], []

    # Fast text pre-check: skip expensive table scanning if page has no sensitive headers
    try:
        page_text = page.get_text()
        if not SENSITIVE_COLUMN_HEADER_RX.search(page_text):
            return [], []
    except Exception:
        pass

    redact_boxes: List["fitz.Rect"] = []
    candidates: List[Tuple[str, str, "fitz.Rect"]] = []
    covered_areas: List["fitz.Rect"] = []
    pad = getattr(config, "BOX_PAD", 1.2)
    redact_headers = getattr(config, "REDACT_TABLE_HEADERS", True)

    # =========================================================================
    # 1. BORDERED TABLES (PyMuPDF built-in find_tables)
    # =========================================================================
    try:
        tabs = page.find_tables()
        for tab in tabs:
            if not tab.header or not tab.rows:
                continue

            headers = [h or "" for h in tab.header.names]
            sensitive_col_indices: Dict[int, str] = {}
            for col_idx, col_name in enumerate(headers):
                if SENSITIVE_COLUMN_HEADER_RX.search(col_name):
                    cat = classify_column(col_name)
                    if cat:
                        sensitive_col_indices[col_idx] = cat

            # Check row 0 as header fallback if header.names was empty
            if not sensitive_col_indices and len(tab.rows) > 1:
                for col_idx, cell_box in enumerate(tab.rows[0].cells):
                    if cell_box:
                        cell_txt = page.get_text("text", clip=fitz.Rect(cell_box)).strip()
                        if SENSITIVE_COLUMN_HEADER_RX.search(cell_txt):
                            cat = classify_column(cell_txt)
                            if cat:
                                sensitive_col_indices[col_idx] = cat

            if not sensitive_col_indices:
                continue

            start_row = 0 if redact_headers else 1
            for row_idx, row in enumerate(tab.rows[start_row:], start=start_row):
                for col_idx, cat in sensitive_col_indices.items():
                    if col_idx < len(row.cells) and row.cells[col_idx]:
                        c_box = row.cells[col_idx]
                        cell_rect = fitz.Rect(c_box)
                        if cell_rect.is_empty or cell_rect.width < 3.0 or cell_rect.height < 3.0:
                            continue

                        cell_padded = fitz.Rect(
                            cell_rect.x0 - pad, cell_rect.y0 - pad,
                            cell_rect.x1 + pad, cell_rect.y1 + pad
                        )
                        redact_boxes.append(cell_padded)

                        txt = page.get_text("text", clip=cell_rect).strip()
                        clean_txt = re.sub(r"\s+", " ", txt).strip(" -:\t\n")
                        # Skip adding bare header text to candidate list if row_idx == 0
                        if clean_txt and len(clean_txt) >= 2 and not protected(clean_txt):
                            if row_idx > 0 or not SENSITIVE_COLUMN_HEADER_RX.fullmatch(clean_txt):
                                candidates.append((clean_txt, cat, cell_padded))

            if tab.bbox:
                covered_areas.append(fitz.Rect(tab.bbox))
    except Exception:
        pass

    # =========================================================================
    # 2. BORDERLESS / TEXT-ALIGNED SCHEDULES
    # =========================================================================
    has_borderless = bool(
        BORDERLESS_SCHEDULE_HEADER_RX.search(page_text) or
        re.search(
            r"\b(?:SCHEDULE|SCHEDULES|EQUIPMENT\s+LIST|FIXTURE\s+LIST|FINISH\s+LEGEND)\b",
            page_text,
            re.IGNORECASE,
        )
    )
    if not has_borderless:
        return redact_boxes, candidates

    words = page.get_text("words")
    if not words:
        return redact_boxes, candidates

    # Group words by line y-midpoint
    lines_by_y: Dict[float, List[Tuple]] = {}
    for w in words:
        w_rect = fitz.Rect(w[:4])
        # Skip words already inside bordered tables
        if any(w_rect in ca for ca in covered_areas):
            continue
        y_mid = round((w[1] + w[3]) / 2.0, 0)
        found_bucket = False
        for bucket_y in list(lines_by_y.keys()):
            if abs(bucket_y - y_mid) <= 4.0:
                lines_by_y[bucket_y].append(w)
                found_bucket = True
                break
        if not found_bucket:
            lines_by_y[y_mid] = [w]

    sorted_y = sorted(lines_by_y.keys())

    for idx, hy in enumerate(sorted_y):
        line_words = sorted(lines_by_y[hy], key=lambda w: w[0])
        line_text = " ".join(w[4] for w in line_words)

        # Reject normal sentences and general notes from being treated as schedule headers
        if (len(line_words) > 12 or
                line_text.strip().endswith((".", ";")) or
                re.match(r"^(\d+[\.\)]|[A-Z][\.\)]|<<<)", line_text.strip()) or
                re.search(r"\b(?:SHALL|NOTIFY|ASSUMES|PRIOR|SECTION|COMPLY|REQUIRE|SPECIFICATIONS?|DRAWINGS?|UNLESS|SHOWN|DIMENSIONS?|COORDINATE|VERIFY|MAINTAINED|SAFETY|PERSONNEL|ALIGN|GANG|OFFSET|PROVIDE|REFER|PENETRATIONS|INDICATES|KEYNOTE|NOTE)\b",
                          line_text, re.IGNORECASE)):
            continue

        if BORDERLESS_SCHEDULE_HEADER_RX.search(line_text) and len(line_words) >= 2:
            # Cluster line words into columns by gap threshold
            cols: List[List[Tuple]] = []
            cur_col = [line_words[0]]
            for w in line_words[1:]:
                # If gap between words > 16pt, it separates distinct columns
                if w[0] - cur_col[-1][2] > 16.0:
                    cols.append(cur_col)
                    cur_col = [w]
                else:
                    cur_col.append(w)
            cols.append(cur_col)

            # Identify which columns in this schedule header are sensitive
            sensitive_cols: List[Tuple[str, str, float, float, List[Tuple]]] = []
            for c_idx, c in enumerate(cols):
                c_text = " ".join(w[4] for w in c)
                if SENSITIVE_COLUMN_HEADER_RX.search(c_text):
                    prev_x1 = cols[c_idx - 1][-1][2] if c_idx > 0 else 0.0
                    next_x0 = cols[c_idx + 1][0][0] if c_idx + 1 < len(cols) else page.mediabox.width
                    x0 = (c[0][0] + prev_x1) / 2.0 if c_idx > 0 else c[0][0] - 10.0
                    x1 = (c[-1][2] + next_x0) / 2.0 if c_idx + 1 < len(cols) else c[-1][2] + 180.0
                    cat = classify_column(c_text)
                    if cat:
                        sensitive_cols.append((c_text, cat, x0, x1, c))

            if not sensitive_cols:
                continue

            # Redact header tokens if enabled
            if redact_headers:
                for _c_text, _cat, _x0, _x1, header_tokens in sensitive_cols:
                    hr = fitz.Rect(
                        min(w[0] for w in header_tokens) - pad,
                        min(w[1] for w in header_tokens) - pad,
                        max(w[2] for w in header_tokens) + pad,
                        max(w[3] for w in header_tokens) + pad
                    )
                    redact_boxes.append(hr)

            # Traverse downward collecting data rows in this schedule
            prev_dy = hy
            STOP_TOKENS = {
                "and", "for", "not", "the", "altered", "ancillary", "approval",
                "centimeter", "material", "existing", "none", "n/a", "no", "yes"
            }
            for dy in sorted_y[idx + 1:]:
                # Table ends if vertical gap > 35pt
                if dy - prev_dy > 35.0:
                    break
                prev_dy = dy
                d_words = lines_by_y[dy]
                row_text = " ".join(w[4] for w in d_words).strip()
                # Stop if hitting numbered notes, keynotes, or specification prose
                if re.match(r"^(\d+[\.\)]|[A-Z][\.\)]|<<<)", row_text) or re.search(
                    r"\b(?:SHALL|NOTIFY|ASSUMES|SECTION|COMPLY|SPECIFICATIONS?|DRAWINGS?|UNLESS|GENERAL\s+NOTES)\b",
                    row_text,
                    re.IGNORECASE,
                ):
                    break

                for _col_name, cat, cx0, cx1, _ in sensitive_cols:
                    matching_words = [
                        w for w in d_words
                        if (w[0] >= cx0 - 8.0 and w[2] <= cx1 + 8.0)
                    ]
                    if matching_words:
                        entry_text = " ".join(w[4] for w in sorted(matching_words, key=lambda w: w[0]))
                        entry_clean = entry_text.strip(" -:\t\n")
                        # Reject short stop words and protected glossary terms
                        if not entry_clean or len(entry_clean) < 3 or entry_clean.lower() in STOP_TOKENS:
                            continue
                        if protected(entry_clean):
                            continue

                        r = fitz.Rect(
                            min(w[0] for w in matching_words) - pad,
                            min(w[1] for w in matching_words) - pad,
                            max(w[2] for w in matching_words) + pad,
                            max(w[3] for w in matching_words) + pad
                        )
                        redact_boxes.append(r)
                        candidates.append((entry_clean, cat, r))

    return redact_boxes, candidates

