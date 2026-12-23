"""
Candidate scanner and CSV review sheet manager.
"""

from __future__ import annotations

import csv
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import List, Optional, Sequence, Dict

import fitz

from ..core import config
from ..core.models import Cand, RANK, CSV_COLUMNS, tokens, lines
from ..core.glossary import norm, protected, semantic_ok
from ..core.geometry import get_existing_redactions, is_already_redacted
from ..detection.detectors import DETECTORS
from ..detection.fields import find_labeled_field_values, find_stamp_orgs
from ..detection.logos import learn_text_marks
from ..detection.stamps import find_stamps
from ..detection.consultants import find_consultant_blocks
from ..detection.raster_evaluator import RasterImageEvaluator
from ..detection.tables import find_sensitive_table_cells


def scan(doc) -> List[Cand]:
    """Scan document for sensitive candidates."""
    found: "OrderedDict[str, Cand]" = OrderedDict()

    address_cats = {
        "full_address", "street_address", "street_name", "letter_spaced_street", "city_state_zip",
        "pin_code", "suite_line", "suite_lb_line", "firm_registration_number", "labelled_address",
        "address_value", "company_brand", "stamp", "consultant_block",
        "project_name", "project_number", "role_value", "labelled_person", "labelled_company", "company_value",
        "table_manufacturer", "table_contact", "table_person",
        "table_organization", "table_column_cell",
        "permit_section4", "job_address", "owner_name", "notary_signers",
        "notary_seal_signature", "notary_optional_details", "special_restrictions_signature",
        "signature_line", "signature", "printed_name", "engineer_stamp_signature",
        "dbi_approval_stamp", "tier_assignment", "professional_card"
    }

    def add(text: str, cat: str, conf: str, pno: int, ctx: str):
        text = text.strip(" .,;:")
        is_exempt_num = (
            (cat == "project_number" and
             re.fullmatch(
                 r"(?=[A-Z0-9#.\-]{4,24}$)(?=.*[\d#.\-])[A-Z0-9][A-Z0-9#.\-]*",
                 text, re.IGNORECASE))
            or cat in address_cats
        )
        if (len(text) < 3
                or (protected(text) and not is_exempt_num)
                or not semantic_ok(text, cat, ctx)):
            return
        k = norm(text)
        if k in found:
            c = found[k]
            c.hits += 1
            if pno not in c.pages:
                c.pages.append(pno)
            if RANK[conf] > RANK[c.conf]:
                c.conf, c.cat = conf, cat
        else:
            found[k] = Cand(text, cat, conf, [pno], 1, ctx[:160])

    for pno, page in enumerate(doc, 1):
        existing = get_existing_redactions(page) if config.IGNORE_ALREADY_REDACTED else []
        for line_text, _ts, _sp in lines(tokens(page)):
            if not line_text.strip():
                continue
            for cat, conf, rx in DETECTORS:
                for m in rx.finditer(line_text):
                    val = m.group(1) if (m.lastindex and m.group(1)) else m.group(0)
                    add(val, cat, conf, pno, line_text)

        for value, category, rect in find_labeled_field_values(page):
            if existing and is_already_redacted(rect, existing):
                continue
            add(value, category, "high", pno, f"value adjacent to {category} label")
        for value, rect in find_stamp_orgs(page):
            if existing and is_already_redacted(rect, existing):
                continue
            add(value, "stamp_org", "high", pno,
                "firm name in plot stamp next to FILE INFORMATION label")
        for _box, cands_list in [find_sensitive_table_cells(page)]:
            for value, category, rect in cands_list:
                if existing and is_already_redacted(rect, existing):
                    continue
                add(value, category, "high", pno, f"value in sensitive table column: {category}")
        for srect in find_stamps(page):
            if existing and is_already_redacted(srect, existing, threshold=0.70):
                continue
            add(f"STAMP: p{pno} [{srect.x0:.1f}, {srect.y0:.1f}, {srect.x1:.1f}, {srect.y1:.1f}]",
                "stamp", "high", pno, "professional stamp / seal compartment")
        for crect in find_consultant_blocks(page):
            if existing and is_already_redacted(crect, existing, threshold=0.70):
                continue
            add(f"CONSULTANT_BLOCK: p{pno} [{crect.x0:.1f}, {crect.y0:.1f}, {crect.x1:.1f}, {crect.y1:.1f}]",
                "consultant_block", "high", pno, "unified consultant block in title block")
        from ..detection.logos import find_project_logo_slots
        for ps in find_project_logo_slots(page):
            if existing and is_already_redacted(ps, existing, threshold=0.70):
                continue
            add(f"PROJECT_LOGO: p{pno} [{ps.x0:.1f}, {ps.y0:.1f}, {ps.x1:.1f}, {ps.y1:.1f}]",
                "company_brand", "high", pno, "project client branding logo in title block")

        from ..detection.forms_and_notaries import (
            find_embedded_forms_and_notaries,
            find_native_licensing_and_signatures,
        )
        for f_rect, f_cat, f_desc in find_embedded_forms_and_notaries(page):
            if existing and is_already_redacted(f_rect, existing, threshold=0.70):
                continue
            add(f"{f_cat.upper()}: p{pno} [{f_rect.x0:.1f}, {f_rect.y0:.1f}, {f_rect.x1:.1f}, {f_rect.y1:.1f}]",
                f_cat, "high", pno, f_desc)
        for n_rect, n_cat, n_desc in find_native_licensing_and_signatures(page):
            if existing and is_already_redacted(n_rect, existing, threshold=0.70):
                continue
            add(f"{n_cat.upper()}: p{pno} [{n_rect.x0:.1f}, {n_rect.y0:.1f}, {n_rect.x1:.1f}, {n_rect.y1:.1f}]",
                n_cat, "high", pno, n_desc)

    if config.LOGO_TEXT_MARKS:
        per_text: Dict[str, set] = defaultdict(set)
        for (_q, txt) in learn_text_marks(doc):
            per_text[txt].add(_q)
        for txt, qs in per_text.items():
            k = norm(txt)
            if k in found or protected(txt):
                continue
            found[k] = Cand(txt.title() if txt.isupper() else txt,
                            "title_block_text", "medium",
                            list(range(1, doc.page_count + 1)),
                            doc.page_count, "recurs in title block on most sheets")

    if config.RASTER_EVAL_ENABLED:
        for rcand in RasterImageEvaluator.evaluate_document(doc):
            # Add any sensitive text discovered by OCR inside the raster image
            for val, cat, conf in rcand.ocr_findings:
                add(val, cat, conf, rcand.page_num,
                    f"OCR extracted from raster image on p{rcand.page_num}: '{val}'")

            # Add the raster image bounding box candidate
            if rcand.confidence_score >= config.RASTER_CONFIDENCE_REVIEW:
                c = rcand.to_cand()
                k = norm(c.text)
                if k not in found:
                    found[k] = c

    return _dedupe(list(found.values()))


def _dedupe(cands: List[Cand]) -> List[Cand]:
    """Remove rows that are only a fragment/variant of another row."""
    keyed = [(norm(c.text), c) for c in cands]
    drop = set()
    for ka, a in keyed:
        for kb, b in keyed:
            if a is b or ka == kb or ka not in kb:
                continue
            if a.cat in ("city_state_zip", "full_address", "pin_code", "street_address", "street_name",
                         "letter_spaced_street", "firm_registration_number", "suite_lb_line",
                         "stamp", "consultant_block", "company_brand",
                         "table_manufacturer", "table_contact", "table_person", "table_organization", "table_column_cell"):
                continue
            if b.cat == "cad_file_path":
                # Never let a CAD file path suppress an actual standalone entity or title block term
                continue
            if a.cat in ("title_block_text", "company_legal", "company_descriptive", "project_name", "labelled_company", "labelled_person", "copyright"):
                # Real standalone entities must be preserved in the candidate list
                continue
            if a.cat == b.cat:
                drop.add(id(b) if a.cat == "phone" else id(a))
            elif RANK[a.conf] < RANK[b.conf]:
                drop.add(id(a))
    return [c for c in cands if id(c) not in drop]


def write_csv(cands: List[Cand], path: Path) -> None:
    """Write the review sheet CSV."""
    if str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for c in sorted(cands, key=lambda x: (-RANK[x.conf], -x.hits)):
            if c.conf in ("high", "medium"):
                dec = "redact"
            elif c.cat in config.AUTO_MEDIUM_CATEGORIES:
                dec = "redact"
            else:
                dec = "review"
            pg = ",".join(map(str, c.pages[:12])) + ("..." if len(c.pages) > 12 else "")
            w.writerow([dec, c.text, c.cat, c.conf, c.hits, pg, c.ctx])


def read_csv_terms(path: Path) -> List[str]:
    """Return only the rows the operator marked `redact`."""
    out = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (r.get("DECISION") or "").strip().lower() in ("redact", "y", "yes", "1", "true"):
                t = (r.get("TEXT") or "").strip()
                if t:
                    out.append(t)
    return out


def resolve_terms(pdf: Path, review: Optional[Path], extra: Sequence[str],
                  auto: bool) -> List[str]:
    """Compile final list of unique terms to be redacted using both rules and LLM."""
    terms = list(config.ALWAYS_REDACT) + list(extra or [])
    numeric_project_ids = set()

    if review:
        terms += read_csv_terms(review)
        if config.LLM_VERIFY_ENABLED:
            from .llm_verifier import verify_low_confidence_csv, has_llm_credentials
            if has_llm_credentials():
                try:
                    st = verify_low_confidence_csv(review)
                    if st.get("low_redacted", 0) > 0:
                        print(f"  LLM verified and promoted {st['low_redacted']} low-confidence item(s) to REDACT.")
                        terms = list(config.ALWAYS_REDACT) + list(extra or []) + read_csv_terms(review)
                except Exception as e:
                    print(f"  ! LLM verification warning: {e}; continuing with rule-based decisions.")
            else:
                print("  Notice: No active LLM key in .env; using rule-based decisions from review sheet.")

    if auto or not (review or extra):
        doc = fitz.open(pdf)
        candidates = scan(doc)
        if config.LLM_VERIFY_ENABLED:
            from .llm_verifier import verify_low_confidence_candidates, has_llm_credentials
            if has_llm_credentials():
                low_cnt = sum(1 for c in candidates if c.conf.lower() == "low")
                if low_cnt > 0:
                    print(f"  Consulting LLM on {low_cnt} low-confidence candidate(s)...")
                    try:
                        promoted = verify_low_confidence_candidates(candidates)
                        if promoted > 0:
                            print(f"  LLM verified and approved {promoted} low-confidence candidate(s) for redaction.")
                    except Exception as e:
                        print(f"  ! LLM verification warning: {e}; using rule-based candidates only.")
            else:
                print("  Notice: No active LLM key in .env; proceeding with rule-based detection (High + Medium).")

        numeric_project_ids = {
            norm(c.text) for c in candidates
            if c.cat == "project_number" and c.text.isdigit()
        }
        terms += [
            c.text for c in candidates
            if (c.conf in ("high", "medium") and c.cat in config.AUTO_CATEGORIES)
            or c.conf == "medium"
            or c.cat in config.AUTO_MEDIUM_CATEGORIES
        ]
        doc.close()
    never = {norm(x) for x in config.NEVER_REDACT}
    always = {norm(x) for x in config.ALWAYS_REDACT}
    seen, clean = set(), []
    for t in terms:
        k = norm(t)
        if (not k or k in seen or k in never
                or (protected(t) and k not in numeric_project_ids
                    and k not in always)):
            continue
        seen.add(k)
        clean.append(t)
    clean.sort(key=len, reverse=True)
    return clean

