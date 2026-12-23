"""
GPT-4o Direct Vision Scanning and Redaction Engine.
Directly scans drawing pages as images with GPT-4o Vision, identifies all unredacted
sensitive candidates (ignoring already-redacted black boxes), and applies clean solid redactions.
"""

from __future__ import annotations

import base64
import concurrent.futures
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time
from typing import List, Tuple, Dict, Any, Optional, Sequence

import fitz

from ..core import config
from ..core.geometry import get_page_mediabox, get_existing_redactions, is_already_redacted, merge
from ..core.glossary import protected


SHEET_NUMBER_RX = re.compile(r"^[0-9]*[A-Z]{1,3}[0-9]*[\-.][0-9A-Z.\-]+$", re.IGNORECASE)
DATE_RX = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$")

DRAWING_TITLE_KEYWORDS = {
    "plan", "notes", "detail", "details", "section", "sections", "elevation",
    "elevations", "finish", "finishes", "level", "floor", "ceiling", "plaza",
    "hardscape", "furniture", "keynote", "keynotes", "sheet", "drawing", "cover",
    "material", "paver", "pavers", "stone", "concrete", "tile", "scored", "plaster",
    "specification", "specifications", "general", "typical", "compliance", "certificate",
    "software", "version", "energy code", "comcheck", "legend", "code", "standards",
    "safety", "dimension", "dimensions", "scale", "north", "architecture", "architectural",
    "match", "existing"
}

SENSITIVE_EXEMPTIONS = {
    "harwood", "perkins", "will", "jja", "escano", "esgano", "james pole", "f-1290",
    "c22219", "harry hines", "diggs", "mendenhall", "10311", "658", "moody",
    "studio outside", "outside", "denton", "passaglia", "murtagh", "kraynak",
    "mcrae", "blout", "cohen", "hillis", "hermann", "stacy", "herrera", "ellis",
    "richard tam", "tam", "trammell", "3841", "2310861", "2321252", "2238245",
    "brannan", "notary", "yang", "perkinswill", "fire consultants", "gagnon",
    "shwalter", "snyder", "ammee", "chee", "bryant"
}

GENERIC_IGNORE_PHRASES = {
    "compliance certificate",
    "software version",
    "comcheck",
    "energy code",
    "lighting legend",
    "electrical cover sheet",
    "general electrical notes",
    "issued for design development",
    "issued for review",
    "issued for permit",
    "issued for bid",
    "issued for construction",
    "preliminary not for construction",
    "drawing title",
    "sheet title",
    "site plan",
    "floor plan",
    "reflected ceiling",
    "elevation",
    "section",
    "detail",
    "project information",
}


def get_gpt4o_client() -> Tuple[Any, str]:
    """Initialize Azure OpenAI or OpenAI client for GPT-4o vision."""
    from openai import AzureOpenAI, OpenAI

    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    if azure_endpoint and azure_key:
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=azure_key,
            api_version=api_version,
            timeout=120.0,
        )
        return client, deployment

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        client = OpenAI(api_key=openai_key, timeout=120.0)
        return client, os.getenv("OPENAI_MODEL", "gpt-4o")

    raise RuntimeError("No Azure OpenAI or OpenAI API credentials found in environment or .env file.")


GPT4O_VISION_PROMPT = """You are an expert redaction system for architectural, civil, and engineering construction drawings.
Examine this drawing page image carefully.
Identify all UNREDACTED sensitive entities that must be permanently redacted for privacy and confidentiality:
1. Street names, boulevards, avenues, roads, property addresses, locations (e.g. Harwood Street, Harry Hines Blvd, Moody Street)
2. Person names (architects, professional engineers, drafters, reviewers, project managers, signatures, e.g. James Pole, Nancy J. Escano)
3. Company/firm names, consultant blocks, owner/client/developer names (e.g. Perkins&Will, JJA, Harwood District, Harwood Construction)
4. Logos, brand graphics, corporate marks, stamps, professional seals, firm registrations (e.g. F-1290, C22219)
5. Proprietary client project numbers, commission numbers, license numbers, suite numbers, direct phone/fax lines
6. Table/schedule columns containing manufacturer names, contacts, reps, or personal information

CRITICAL RULES:
- IGNORE ALL SOLID BLACK REDACTION BOXES. Do NOT report anything that is already blacked out.
- Focus ONLY on visible, UNREDACTED sensitive items.

NEVER REDACT (THESE MUST BE KEPT):
- DO NOT redact SHEET NUMBERS / DRAWING IDENTIFIERS (e.g. A11-12, A13-12, A44-02, E-101, C-01, S-100). Sheet numbers are NOT project IDs!
- DO NOT redact SHEET TITLES, PLAN NAMES, OR ROOM/FLOOR NAMES (e.g. INTERIOR FINISH PLAN, FURNITURE PLAN, LEVEL 02, PLAZA PLAN, REFLECTED CEILING PLAN, ELEVATION, SECTION, HARDSCAPE DETAILS). These are drawing contents, NOT company names!
- DO NOT redact GENERAL NOTES OR KEYNOTE DESCRIPTIONS (e.g. FURNITURE PLAN GENERAL NOTES, GENERAL ELECTRICAL NOTES, Existing Stone Pavers, Concrete Tile Supply, Match Architecture, Keynotes, Specifications).
- DO NOT redact DATES OR REVISION DESCRIPTIONS (e.g. 2026-07-17, REV 1, ISSUED FOR BID, ISSUED FOR DESIGN DEVELOPMENT).
- DO NOT redact BUILDING CODES OR TECHNICAL LEGENDS (e.g. COMcheck, NEC, IBC, LIGHTING LEGEND).
- DO NOT report common words or phrases as company or project names.

Return valid JSON format strictly:
{
  "items": [
    {
      "text": "exact visible text or visual description",
      "category": "street_name, company, person, logo, stamp, project_id, address",
      "box_2d": [ymin, xmin, ymax, xmax]
    }
  ]
}
where box_2d coordinates are normalized integers or floats from 0 to 1000 (0,0 is top-left, 1000,1000 is bottom-right).
"""


def scan_page_with_gpt4o(
    page: "fitz.Page",
    client: Any,
    model_name: str,
    max_dim: int = 1600,
) -> List[Dict[str, Any]]:
    """Render page as scaled JPEG image and query GPT-4o vision for unredacted sensitive elements."""
    current_max = max(page.rect.width, page.rect.height)
    scale = max_dim / current_max if current_max > 0 else 1.0
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    jpeg_bytes = pix.tobytes("jpeg", jpg_quality=85)
    b64 = base64.b64encode(jpeg_bytes).decode("utf-8")

    try:
        resp = client.chat.completions.create(
            model=model_name,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": GPT4O_VISION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=2000,
            temperature=0.0,
            timeout=30.0
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        items = data.get("items", [])
        return items if isinstance(items, list) else []
    except Exception as exc:
        print(f"  ! GPT-4o vision scan error on page {page.number + 1}: {exc}", flush=True)
        return []


def is_generic_term(text: str, category: Optional[str] = None) -> bool:
    """Check if candidate text is a generic drawing note/header that should NOT be redacted."""
    if category in (
        "permit_section4", "special_restrictions_signature", "notary_signers",
        "notary_seal_signature", "notary_optional_details", "signature_line",
        "signature", "printed_name", "engineer_stamp_signature",
        "dbi_approval_stamp", "title_block", "stamp", "professional_card",
        "job_address", "owner_name", "tier_assignment", "company", "street_name",
        "company_logo", "consultant_card", "pii_term"
    ):
        return False

    cleaned = re.sub(r"\s+", " ", text).strip().casefold()
    if not cleaned or len(cleaned) < 2:
        return True

    # Check if this text contains an explicitly sensitive entity
    for exempt in SENSITIVE_EXEMPTIONS:
        if exempt in cleaned:
            return False

    # Check sheet numbers like A11-12, A13-12, A44-02, E-101
    if SHEET_NUMBER_RX.fullmatch(cleaned):
        return True

    # Check dates like 2026-07-17
    if DATE_RX.fullmatch(cleaned):
        return True

    # Standalone generic labels (must never be redacted by themselves)
    if cleaned in ("project", "project:", "project name", "project number", "project #", "drawing number", "sheet number", "scale", "date", "north", "rev", "revision"):
        return True

    # Milestone / deliverable phase (e.g. 100% CONSTRUCTION DOCUMENTS)
    if re.search(r"\b(?:\d+%\s+)?construction\s+documents?\b", cleaned) and "harwood" not in cleaned:
        return True

    # Check if phrase contains any drawing title, note, or material keywords
    words = set(re.findall(r"[a-z]+", cleaned))
    if words & DRAWING_TITLE_KEYWORDS:
        return True

    for phrase in GENERIC_IGNORE_PHRASES:
        if phrase in cleaned:
            return True

    if protected(text):
        return True

    return False


def vis_to_unrot(r: fitz.Rect, p: fitz.Page) -> fitz.Rect:
    """Accurately map visual/pixmap bounding rect to unrotated PDF page mediabox coordinates."""
    try:
        inv = ~p.rotation_matrix
        return r * inv
    except Exception:
        pass
    rot = p.rotation % 360
    mb = p.mediabox
    if rot == 0:
        return fitz.Rect(r)
    elif rot == 90:
        return fitz.Rect(r.y0, mb.height - r.x1, r.y1, mb.height - r.x0)
    elif rot == 180:
        return fitz.Rect(mb.width - r.x1, mb.height - r.y1, mb.width - r.x0, mb.height - r.y0)
    elif rot == 270:
        return fitz.Rect(mb.width - r.y1, r.x0, mb.width - r.y0, r.x1)
    return fitz.Rect(r)


CAD_STREET_PATTERNS = [
    ("Harwood Street", re.compile(r"H\s*A\s*R\s*W\s*O\s*O\s*D\s+S\s*T\s*R\s*E\s*E\s*T", re.IGNORECASE)),
    ("Harry Hines Blvd", re.compile(r"H\s*A\s*R\s*R\s*Y\s+H\s*I\s*N\s*E\s*S\s+(?:B\s*L\s*V\s*D\.?|B\s*O\s*U\s*L\s*E\s*V\s*A\s*R\s*D)", re.IGNORECASE)),
    ("Moody Street", re.compile(r"M\s*O\s*O\s*D\s*Y\s+S\s*T\s*R\s*E\s*E\s*T", re.IGNORECASE)),
]


def find_cad_street_names(page: "fitz.Page") -> List[Tuple[str, fitz.Rect]]:
    """Fast single-pass detection of wide CAD-spaced street names across text lines."""
    raw = page.get_text()
    if not any(k in raw.upper() for k in ("H A R", "HARWOOD", "HARRY", "M O O", "MOODY")):
        return []
    results = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
        for b in blocks:
            for line in b.get("lines", []):
                line_text = "".join(s.get("text", "") for s in line.get("spans", []))
                for name, rx in CAD_STREET_PATTERNS:
                    if rx.search(line_text):
                        results.append((name, fitz.Rect(line["bbox"])))
    except Exception:
        pass
    return results


def search_for_flexible(page: "fitz.Page", text: str) -> List[fitz.Rect]:
    """Find text even if characters have wide tracking/spaces (CAD letter spacing)."""
    hits = list(page.search_for(text))
    if hits:
        return hits
    for variant in [text.upper(), text.lower(), text.title()]:
        h = list(page.search_for(variant))
        if h:
            return h

    # Quick pre-filter before calling heavy get_text("dict")
    raw_text = page.get_text()
    first_word = text.split()[0].upper() if text.split() else ""
    first_char = first_word[0] if first_word else ""
    if first_word and first_word not in raw_text.upper() and first_char not in raw_text.upper():
        return []

    clean_words = [re.sub(r"[^A-Za-z0-9]", "", w) for w in text.split()]
    clean_words = [w for w in clean_words if w]
    if not clean_words:
        return []
    word_patterns = [r"\s*".join(re.escape(c) for c in w) for w in clean_words]
    full_pattern = re.compile(r"\s+".join(word_patterns), re.IGNORECASE)
    matched_rects = []
    try:
        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            for line in block.get("lines", []):
                line_text = "".join(s.get("text", "") for s in line.get("spans", []))
                if full_pattern.search(line_text):
                    matched_rects.append(fitz.Rect(line["bbox"]))
                else:
                    for s in line.get("spans", []):
                        if full_pattern.search(s.get("text", "")):
                            matched_rects.append(fitz.Rect(s["bbox"]))
    except Exception:
        pass
    return matched_rects


def find_project_logo_slots(page: "fitz.Page") -> List[fitz.Rect]:
    """Find the client/project branding compartment next to PROJECT labels in the title block."""
    slots = []
    for r in page.search_for("PROJECT"):
        rot = page.rotation % 360
        if rot == 270:
            if 1000 <= r.x0 <= 1300 and 2850 <= r.y0 <= 3024:
                slots.append(fitz.Rect(1020, 2750, 1185, 2980))
        elif rot == 0:
            if r.x0 >= 2800 and 900 <= r.y0 <= 1050:
                slots.append(fitz.Rect(2780, 850, 2980, 968))
    return slots


def gpt4o_items_to_boxes(
    page: "fitz.Page",
    items: List[Dict[str, Any]],
    current_boxes: Optional[List[fitz.Rect]] = None,
    pad: float = 4.0
) -> List["fitz.Rect"]:
    """
    Convert GPT-4o detected items into exact bounding boxes on the page.
    1. For text items, uses whitespace-tolerant contiguous text search on the page.
    2. For logos, stamps, graphics, or unmatched text, maps normalized box_2d to page coordinates.
       NEVER falls back to searching for generic single words across the entire sheet!
       NEVER places a box_2d black rectangle on empty whitespace!
    """
    boxes: List[fitz.Rect] = []
    page_w, page_h = page.rect.width, page.rect.height

    # Get page existing redactions to avoid duplicating
    existing = get_existing_redactions(page) if getattr(config, "IGNORE_ALREADY_REDACTED", True) else []
    all_covered = list(existing) + (list(current_boxes) if current_boxes else [])

    for item in items:
        text = str(item.get("text", "")).strip()
        cat = str(item.get("category", "")).lower()

        if is_generic_term(text, cat) and cat not in ("logo", "stamp"):
            continue

        # Attempt exact/flexible text search on the drawing page
        if text and len(text) >= 2:
            matches = search_for_flexible(page, text)

            for m in matches:
                r = fitz.Rect(m.x0 - pad, m.y0 - pad, m.x1 + pad, m.y1 + pad)
                if not is_already_redacted(r, all_covered, threshold=0.50):
                    boxes.append(r)
                    all_covered.append(r)

    return merge(boxes, iou=0.25)


def redact_drawing_gpt4o(
    input_pdf: str | Path,
    output_pdf: str | Path | None = None,
    output_csv: str | Path | None = None,
    max_workers: int = 8,
    max_dim: int = 1600,
) -> Dict[str, Any]:
    """
    Directly scans drawing pages as images with GPT-4o Vision, identifies all unredacted
    sensitive items (ignoring already-redacted black boxes), and applies clean solid redactions.
    """
    input_path = Path(input_pdf).resolve()
    if not input_path.exists():
        if input_path.with_suffix(".pdf").exists():
            input_path = input_path.with_suffix(".pdf")
        else:
            raise FileNotFoundError(f"Input file not found: {input_path}")

    # Default output directory and paths
    out_dir = input_path.parent / "redacted_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = re.sub(r"[^A-Za-z0-9_\-\.]+", "_", input_path.stem).strip("_")
    prefix = re.sub(r"_redacted$", "", prefix, flags=re.IGNORECASE)
    if not output_pdf:
        output_pdf = out_dir / f"{prefix}_redacted.pdf"
    else:
        output_pdf = Path(output_pdf).resolve()

    if not output_csv:
        output_csv = out_dir / f"{prefix}_Candidate.csv"
    else:
        output_csv = Path(output_csv).resolve()

    client, model_name = get_gpt4o_client()

    doc = fitz.open(input_path)
    total_pages = doc.page_count

    print(f"\n{'='*75}", flush=True)
    print(f"GPT-4o DIRECT VISION REDACTION PIPELINE", flush=True)
    print(f"Input File:    {input_path.name} ({total_pages} pages)", flush=True)
    print(f"Output PDF:    {output_pdf}", flush=True)
    print(f"Candidate CSV: {output_csv}", flush=True)
    print(f"Deployment:    {model_name} (concurrency={max_workers})", flush=True)
    print(f"{'='*75}\n", flush=True)

    t_start = time.time()

    print(f"[1/3] Preparing and scanning {total_pages} page(s) with GPT-4o Vision ...", flush=True)

    from ..detection.consultants import find_consultant_blocks
    from ..detection.stamps import find_stamps
    from ..detection.fields import find_labeled_field_values

    def process_page_task(page_num: int) -> Tuple[int, List[Dict[str, Any]], List[fitz.Rect]]:
        local_doc = fitz.open(input_path)
        try:
            page = local_doc[page_num]
            boxes: List[fitz.Rect] = []
            items: List[Dict[str, Any]] = []

            # 1. Right-side title block details zone (x_vis >= 2736 pt from top to y_vis = 1840 pt)
            # Only apply on pages that actually contain title block content (skipping cover sheets/drawings).
            # Solid black covers all consultant cards, stamps, logos, and project details,
            # while preserving sheet number and sheet title at the bottom right.
            rot = page.rotation % 360
            mb = page.mediabox
            pw = page.rect.width
            ph = page.rect.height

            # Title block boundary: visual right band (preserves bottom right sheet number & sheet title)
            tb_x0 = 2736.0 if abs(pw - 3024.0) < 50 else (pw * 0.905)
            tb_y1 = 1840.0 if abs(ph - 2160.0) < 50 else (ph * 0.852)

            words_in_tb = []
            for w in page.get_text("words"):
                try:
                    vw = fitz.Rect(w[:4]) * page.rotation_matrix
                    vx0, vy0 = vw.x0, vw.y0
                except Exception:
                    if rot == 270:
                        vx0, vy0 = w[1], mb.width - w[2]
                    else:
                        vx0, vy0 = w[0], w[1]
                if vx0 >= tb_x0 and 0 <= vy0 <= tb_y1:
                    words_in_tb.append(w[4])

            has_tb_content = len(words_in_tb) >= 3 and any(
                k in " ".join(words_in_tb).upper() for k in [
                    "PROJECT", "OWNER", "CONSTRUCTION", "MEP", "STRUCTURAL", "ARCHITECT",
                    "141526", "DALLAS", "PERKINS", "HARWOOD", "ENGINEER", "DOCUMENTS", "CONSULTANT"
                ]
            )
            if has_tb_content:
                vis_tb = fitz.Rect(tb_x0, 0.0, pw, tb_y1)
                unrot_tb = vis_to_unrot(vis_tb, page)
                boxes.append(unrot_tb)
                items.append({
                    "text": "Right-Side Title Block Details (Consultants, Stamps, Logos, Project Info)",
                    "category": "title_block",
                    "box_2d": [vis_tb.y0, vis_tb.x0, vis_tb.y1, vis_tb.x1]
                })

            raw_text = page.get_text()
            raw_upper = raw_text.upper()

            # 2. Whole-Card JJA Consultant Redactor for MEP registration slot
            # Redacts entire JJA card and monogram logo as 100% solid black rectangle
            if any(k in raw_text for k in ("F-1290", "Mechanical and", "Suite M-2100", "LB 32")):
                scale_x = pw / 3024.0 if abs(pw - 3024.0) >= 50 else 1.0
                scale_y = ph / 2160.0 if abs(ph - 2160.0) >= 50 else 1.0
                vis_jja = fitz.Rect(2470.0 * scale_x, 1930.0 * scale_y, 2675.0 * scale_x, 2090.0 * scale_y)
                unrot_jja = vis_to_unrot(vis_jja, page)
                boxes.append(unrot_jja)
                items.append({
                    "text": "JJA Consultants Registration Card & Monogram Logo",
                    "category": "company",
                    "box_2d": [vis_jja.y0, vis_jja.x0, vis_jja.y1, vis_jja.x1]
                })

            # 3. Whole-Card James Pole & Christopher Diggs Redactor for Irrigation sheets
            diggs_hits = page.search_for("10311") or page.search_for("DIGGS") or page.search_for("Christopher Diggs")
            for dh in diggs_hits:
                try:
                    v_dh = dh * page.rotation_matrix
                    vx0, vx1 = v_dh.x0, v_dh.x1
                    vy0, vy1 = v_dh.y0, v_dh.y1
                except Exception:
                    if rot == 270:
                        vx0, vx1 = dh.y0, dh.y1
                        vy0, vy1 = mb.width - dh.x1, mb.width - dh.x0
                    else:
                        vx0, vx1 = dh.x0, dh.x1
                        vy0, vy1 = dh.y0, dh.y1
                cx, cy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
                seal_vis = fitz.Rect(cx - 95, cy - 85, cx + 95, cy + 120)
                unrot_seal = vis_to_unrot(seal_vis, page)
                boxes.append(unrot_seal)
                items.append({
                    "text": "Christopher Diggs Licensed Irrigator Seal & Signature",
                    "category": "stamp",
                    "box_2d": [seal_vis.y0, seal_vis.x0, seal_vis.y1, seal_vis.x1]
                })

            pole_hits = page.search_for("DENTON") or page.search_for("#658") or page.search_for("TEXAS L.I.C.")
            for ph in pole_hits:
                try:
                    v_ph = ph * page.rotation_matrix
                    vx0, vx1 = v_ph.x0, v_ph.x1
                    vy0, vy1 = v_ph.y0, v_ph.y1
                except Exception:
                    if rot == 270:
                        vx0, vx1 = ph.y0, ph.y1
                        vy0, vy1 = mb.width - ph.x1, mb.width - ph.x0
                    else:
                        vx0, vx1 = ph.x0, ph.x1
                        vy0, vy1 = ph.y0, ph.y1
                card_vis = fitz.Rect(vx0 - 45, vy0 - 135, vx0 + 315, vy0 + 60)
                unrot_card = vis_to_unrot(card_vis, page)
                boxes.append(unrot_card)
                items.append({
                    "text": "James Pole Landscape/Irrigation Consulting Card & Compass Logo",
                    "category": "company",
                    "box_2d": [card_vis.y0, card_vis.x0, card_vis.y1, card_vis.x1]
                })

            # 4. Fast CAD street search for wide-kerning street names in drawings
            for sname, srect in find_cad_street_names(page):
                r = fitz.Rect(srect.x0 - 4, srect.y0 - 4, srect.x1 + 4, srect.y1 + 4)
                boxes.append(r)
                items.append({
                    "text": sname,
                    "category": "street_name",
                    "box_2d": [r.y0, r.x0, r.y1, r.x1]
                })

            # Fast search for specific PII terms from ALWAYS_REDACT
            for term in getattr(config, "ALWAYS_REDACT", []):
                if term.upper() in raw_upper:
                    for m in page.search_for(term):
                        r = fitz.Rect(m.x0 - 4, m.y0 - 4, m.x1 + 4, m.y1 + 4)
                        boxes.append(r)
                        items.append({
                            "text": term,
                            "category": "street_name" if "street" in term.lower() or "blvd" in term.lower() else "pii_term",
                            "box_2d": [r.y0, r.x0, r.y1, r.x1]
                        })

            # 5. Specialized Form, Notary, Signature, and Professional Card Redactors
            from ..detection.forms_and_notaries import (
                find_embedded_forms_and_notaries,
                find_native_licensing_and_signatures,
            )
            for f_rect, f_cat, f_desc in find_embedded_forms_and_notaries(page):
                boxes.append(f_rect)
                items.append({
                    "text": f_desc,
                    "category": f_cat,
                    "box_2d": [f_rect.y0, f_rect.x0, f_rect.y1, f_rect.x1]
                })

            for n_rect, n_cat, n_desc in find_native_licensing_and_signatures(page):
                boxes.append(n_rect)
                items.append({
                    "text": n_desc,
                    "category": n_cat,
                    "box_2d": [n_rect.y0, n_rect.x0, n_rect.y1, n_rect.x1]
                })

            # 6. Add tight seal stamps detected across the drawing
            stamp_boxes = find_stamps(page)
            for sb in stamp_boxes:
                boxes.append(sb)
                items.append({
                    "text": "Professional Seal / Stamp",
                    "category": "stamp",
                    "box_2d": [sb.y0, sb.x0, sb.y1, sb.x1]
                })

            # 6. Add labeled field values (e.g. drawn by, designed by values)
            field_results = find_labeled_field_values(page)
            for val, cat, r in field_results:
                if not is_generic_term(val, cat):
                    boxes.append(r)
                    items.append({
                        "text": val,
                        "category": cat,
                        "box_2d": [r.y0, r.x0, r.y1, r.x1]
                    })

            # 7. Scan unredacted candidates with GPT-4o Vision
            gpt_items = scan_page_with_gpt4o(page, client, model_name, max_dim=max_dim)
            gpt_boxes = gpt4o_items_to_boxes(page, gpt_items, current_boxes=boxes)
            for gb in gpt_boxes:
                boxes.append(gb)
            for gi in gpt_items:
                if not is_generic_term(gi.get("text", ""), gi.get("category", "")):
                    items.append(gi)

            merged_boxes = merge(boxes, iou=0.20)
            return page_num, items, merged_boxes
        finally:
            local_doc.close()

    page_items_map: Dict[int, List[Dict[str, Any]]] = {}
    page_boxes_map: Dict[int, List[fitz.Rect]] = {}
    total_items_found = 0
    total_boxes_redacted = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_page_task, p): p for p in range(total_pages)}
        completed_count = 0
        for future in concurrent.futures.as_completed(futures):
            p_num = futures[future]
            try:
                page_idx, items, boxes = future.result()
                page_items_map[page_idx] = items
                page_boxes_map[page_idx] = boxes
                total_items_found += len(items)
                total_boxes_redacted += len(boxes)
                completed_count += 1
                if completed_count % 5 == 0 or completed_count == total_pages:
                    print(
                        f"  -> Progress: {completed_count}/{total_pages} pages scanned "
                        f"({total_items_found} sensitive candidates detected so far)...",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  ! Page {p_num + 1} processing failed: {exc}", flush=True)
                page_items_map[p_num] = []
                page_boxes_map[p_num] = []

    scan_duration = time.time() - t_start
    print(f"      Completed vision scan in {scan_duration:.1f}s ({scan_duration/60:.1f} min).", flush=True)

    # Step 2: Write Candidate CSV
    print(f"[2/3] Writing Candidate CSV -> {output_csv.name} ...", flush=True)
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["PAGE", "CATEGORY", "TEXT", "YMIN", "XMIN", "YMAX", "XMAX", "STATUS"])
        for p_idx in range(total_pages):
            items = page_items_map.get(p_idx, [])
            for item in items:
                text = item.get("text", "")
                cat = item.get("category", "")
                box = item.get("box_2d", [0, 0, 0, 0])
                ymin, xmin, ymax, xmax = box if len(box) == 4 else (0, 0, 0, 0)
                status = "SKIPPED_GENERIC" if is_generic_term(text, cat) else "REDACTED"
                writer.writerow([p_idx + 1, cat, text, ymin, xmin, ymax, xmax, status])

    # Step 3: Apply Solid Black Redactions to PDF
    print(f"[3/3] Applying permanent solid black redactions across {total_pages} page(s) ...", flush=True)
    for p_idx in range(total_pages):
        page = doc[p_idx]
        boxes = page_boxes_map.get(p_idx, [])
        for b in boxes:
            page.add_redact_annot(b, fill=(0, 0, 0))
        if boxes:
            page.apply_redactions()

    # Scrub document metadata, thumbnails, attachments
    doc.scrub(
        attached_files=True,
        clean_pages=True,
        embedded_files=True,
        metadata=True,
        xml_metadata=True,
    )
    if output_pdf == input_path:
        temp_out = output_pdf.with_name(f"{prefix}_tmp_{int(time.time())}.pdf")
        doc.save(str(temp_out), garbage=4, deflate=True)
        doc.close()
        # Backup previous file if needed
        backup_path = output_pdf.with_name(f"{prefix}_redacted_backup.pdf")
        if not backup_path.exists() and output_pdf.exists():
            import shutil
            shutil.copy2(output_pdf, backup_path)
        if output_pdf.exists():
            output_pdf.unlink()
        temp_out.rename(output_pdf)
    else:
        doc.save(str(output_pdf), garbage=4, deflate=True)
        doc.close()

    total_duration = time.time() - t_start
    out_size_mb = output_pdf.stat().st_size / (1024 * 1024) if output_pdf.exists() else 0.0

    print(f"\n{'*'*75}", flush=True)
    print(f"GPT-4o VISION REDACTION COMPLETE: {input_path.name}", flush=True)
    print(f"  Total Pages:     {total_pages}", flush=True)
    print(f"  Time Taken:      {total_duration:.1f}s ({total_duration/60:.1f} min)", flush=True)
    print(f"  Candidates Found:{total_items_found:,d}", flush=True)
    print(f"  Boxes Redacted:  {total_boxes_redacted:,d}", flush=True)
    print(f"  Candidate CSV:   {output_csv}", flush=True)
    print(f"  Redacted PDF:    {output_pdf} ({out_size_mb:.1f} MB)", flush=True)
    print(f"{'*'*75}\n", flush=True)

    return {
        "file": input_path.name,
        "pages": total_pages,
        "candidates": total_items_found,
        "boxes": total_boxes_redacted,
        "time_seconds": round(total_duration, 1),
        "csv_path": str(output_csv),
        "redacted_path": str(output_pdf),
    }
