"""
Specialized detector for embedded sub-documents, permit checklists,
notary acknowledgments (Civil Code § 1189), signatures, and professional licensing cards.
"""

from __future__ import annotations

import re
import threading
from typing import List, Tuple, Optional, Dict, Any

import fitz

from ..core import config
from ..core.geometry import vis_to_unrot
from .image_ocr import get_tessdata_dir

_ocr_lock = threading.Lock()


def _ocr_subdoc(page: fitz.Page, img_rect: fitz.Rect, tdir: str, dpi: int = 130):
    """Render crop of an embedded image and run OCR."""
    with _ocr_lock:
        try:
            pix = page.get_pixmap(clip=img_rect, dpi=dpi)
            if pix.width < 50 or pix.height < 50:
                return None, None, None
            m_doc = fitz.open()
            m_page = m_doc.new_page(width=pix.width, height=pix.height)
            m_page.insert_image(m_page.rect, pixmap=pix)
            tp = m_page.get_textpage_ocr(tessdata=tdir, language="eng")
            words = tp.extractWORDS()
            text = tp.extractText()
            m_doc.close()
            return pix, words, text
        except Exception:
            return None, None, None


def _map_rel_box(img_rect: fitz.Rect, pix_w: float, pix_h: float,
                 wx0: float, wy0: float, wx1: float, wy1: float, pad: float = 3.0) -> fitz.Rect:
    """Map pixel coordinates within the subdoc image back to original page coordinates."""
    rx0 = img_rect.x0 + (wx0 / pix_w) * img_rect.width - pad
    ry0 = img_rect.y0 + (wy0 / pix_h) * img_rect.height - pad
    rx1 = img_rect.x0 + (wx1 / pix_w) * img_rect.width + pad
    ry1 = img_rect.y0 + (wy1 / pix_h) * img_rect.height + pad
    return fitz.Rect(rx0, ry0, rx1, ry1)


def find_embedded_forms_and_notaries(page: fitz.Page) -> List[Tuple[fitz.Rect, str, str]]:
    """
    Detect sensitive zones inside embedded sub-documents (permit forms, agreements, notaries).
    Returns [(rect, category, description), ...]
    """
    results: List[Tuple[fitz.Rect, str, str]] = []
    imgs = page.get_images()
    if not imgs:
        return results

    tdir = get_tessdata_dir()
    if not tdir:
        return results

    seen_rects: List[fitz.Rect] = []
    always_terms = {t.upper() for t in getattr(config, "ALWAYS_REDACT", []) if len(t) >= 4}

    for img in imgs:
        for r in page.get_image_rects(img[0]):
            # Embedded letter/legal size docs (width >= 250, height >= 350)
            if r.width < 250 or r.height < 350:
                continue
            aspect = r.height / r.width
            if not (1.05 <= aspect <= 1.70):
                continue
            # Avoid duplicate checks for identical positions
            if any(abs(r.x0 - s.x0) < 5 and abs(r.y0 - s.y0) < 5 for s in seen_rects):
                continue
            seen_rects.append(r)

            pix, words, raw_text = _ocr_subdoc(page, r, tdir, dpi=130)
            if not pix or not words or not raw_text:
                continue

            upper = raw_text.upper()
            pix_w, pix_h = float(pix.width), float(pix.height)

            # ------------------------------------------------------------------
            # Layer 1: Structural Form & Notary Zone Detection
            # ------------------------------------------------------------------

            # 1. Slope and Seismic Hazard Zone Protection Checklist (SF DBI Attachment A / S-19)
            if "SLOPE AND SEISMIC" in upper or ("CHECKLIST" in upper and "SECTION 4" in upper) or ("DEPARTMENT OF BUILDING INSPECTION" in upper and "SLOPE PROTECTION" in upper):
                sec4_y0 = None
                permit_y1 = None
                for w in words:
                    w_txt = w[4].upper()
                    if "SECTION" in w_txt and sec4_y0 is None:
                        sec4_y0 = w[1]
                    if "PERMIT SERVICES" in w_txt or "WWW.SFDBI.ORG" in w_txt:
                        permit_y1 = w[1]

                if sec4_y0:
                    py0 = r.y0 + (sec4_y0 / pix_h) * r.height - 4
                    py1 = r.y0 + ((permit_y1 or (pix_h * 0.96)) / pix_h) * r.height - 4
                    px0 = r.x0 + 0.02 * r.width
                    px1 = r.x0 + 0.98 * r.width
                    results.append((
                        fitz.Rect(px0, py0, px1, py1),
                        "permit_section4",
                        "SF DBI Checklist Section 4 (Engineer Verification, Signature, PE Seal)",
                    ))

                # Job Address & Owner Name in Checklist header
                for i, w in enumerate(words):
                    w_txt = w[4].upper()
                    if "JOB" in w_txt and i + 1 < len(words) and "ADDRESS" in words[i + 1][4].upper():
                        val_x0 = words[i + 1][2] + 5
                        val_y0 = words[i + 1][1] - 3
                        val_y1 = words[i + 1][3] + 6
                        val_x1 = pix_w * 0.55
                        for nw in words[i + 2:i + 12]:
                            if "APPLICATION" in nw[4].upper():
                                val_x1 = nw[0] - 5
                                break
                        addr_rect = _map_rel_box(r, pix_w, pix_h, val_x0, val_y0, val_x1, val_y1)
                        results.append((addr_rect, "job_address", "Permit Checklist Job Address"))

                    if "OWNER" in w_txt and i + 1 < len(words) and "NAME" in words[i + 1][4].upper():
                        val_x0 = words[i + 1][2] + 5
                        val_y0 = words[i + 1][1] - 3
                        val_y1 = words[i + 1][3] + 6
                        val_x1 = pix_w * 0.60
                        for nw in words[i + 2:i + 12]:
                            if "PHONE" in nw[4].upper():
                                val_x1 = nw[0] - 5
                                break
                        owner_rect = _map_rel_box(r, pix_w, pix_h, val_x0, val_y0, val_x1, val_y1)
                        results.append((owner_rect, "owner_name", "Permit Checklist Owner Name"))

                # Review tier assignment at bottom of Page 2 (if present)
                if "ASSIGNMENT OF REVIEW TIER" in upper and "TIER ASSIGNED BY" in upper:
                    for i, w in enumerate(words):
                        if "ASSIGNED" in w[4].upper() and i > 0 and "TIER" in words[i - 1][4].upper():
                            t_y0 = w[1] - 5
                            t_y1 = pix_h * 0.95
                            tier_box = fitz.Rect(r.x0 + 0.05 * r.width,
                                                 r.y0 + (t_y0 / pix_h) * r.height,
                                                 r.x0 + 0.95 * r.width,
                                                 r.y0 + (t_y1 / pix_h) * r.height)
                            results.append((tier_box, "tier_assignment", "DBI Review Tier Assignment & Signature"))
                            break

            # 2. Notary Acknowledgments (Civil Code § 1189 / All-Purpose Acknowledgment)
            if "ACKNOWLEDGMENT" in upper or "ACKNOWLEDGEMENT" in upper or "CIVIL CODE" in upper:
                if any(k in upper for k in ("NOTARY PUBLIC", "PERSONALLY APPEARED", "WITNESS MY HAND", "PENALTY OF PERJURY")):
                    clause_y0 = None
                    clause_y1 = None
                    for i, w in enumerate(words):
                        w_txt = w[4].upper()
                        if clause_y0 is None and w_txt in ("ON", "BEFORE", "PERSONALLY", "STATE"):
                            clause_y0 = w[1] - 5
                        if "PROVED" in w_txt or "SATISFACTORY" in w_txt:
                            clause_y1 = w[3] + 5
                            break
                    if clause_y0:
                        if not clause_y1:
                            clause_y1 = clause_y0 + (pix_h * 0.18)
                        clause_rect = fitz.Rect(
                            r.x0 + 0.04 * r.width,
                            r.y0 + (clause_y0 / pix_h) * r.height,
                            r.x0 + 0.96 * r.width,
                            r.y0 + (clause_y1 / pix_h) * r.height
                        )
                        results.append((clause_rect, "notary_signers", "Notary Introductory Signatory & Notary Name Line"))

                    # Full Notary Seal, Signature, & Optional Document Block
                    # From perjury clause / seal line down through the entire lower certificate
                    perjury_y0 = None
                    for w in words:
                        w_txt = w[4].upper()
                        if "PERJURY" in w_txt or "WITNESS" in w_txt or "SEAL" in w_txt:
                            perjury_y0 = w[1] - 30
                            break
                    if not perjury_y0:
                        perjury_y0 = pix_h * 0.45

                    exec_rect = fitz.Rect(
                        r.x0 + 0.04 * r.width,
                        r.y0 + (perjury_y0 / pix_h) * r.height,
                        r.x0 + 0.96 * r.width,
                        r.y0 + 0.97 * r.height
                    )
                    results.append((exec_rect, "notary_seal_signature", "Notary Official Seal, Signature & Attached Document Block"))

            # 3. Notice of Special Restrictions Under the Planning Code
            if "NOTICE OF SPECIAL RESTRICTIONS UNDER THE PLANNING CODE" in upper:
                for w in words:
                    if "FOR:" in w[4].upper():
                        sig_y0 = w[1] - 5
                        sig_y1 = pix_h * 0.96
                        for w2 in words:
                            if "PAGE" in w2[4].upper() and "OF" in w2[4].upper():
                                sig_y1 = w2[1] - 4
                                break
                        restr_rect = fitz.Rect(
                            r.x0 + 0.04 * r.width,
                            r.y0 + (sig_y0 / pix_h) * r.height,
                            r.x0 + 0.96 * r.width,
                            r.y0 + (sig_y1 / pix_h) * r.height
                        )
                        results.append((restr_rect, "special_restrictions_signature", "Planning Code Special Restrictions Signatures"))
                        break

            # 4. Legal Agreement Signatures & Contact Blocks (Counterparts, Sponsor, City Attorney)
            if "CITY AND COUNTY OF SAN FRANCISCO" in upper:
                # 4a. Execution page: City and Project Sponsor signature blocks
                if any(k in upper for k in ("PROJECT SPONSOR", "APPROVED AS TO FORM", "DIRECTOR OF PLANNING", "COUNTERPARTS", "IN WITNESS WHEREOF")):
                    if any(w[4].upper() in ("BY:", "BY", "SIGNATURE:", "SIGNATURE") for w in words):
                        city_y0 = pix_h * 0.08
                        city_y1 = pix_h * 0.48
                        for w in words:
                            w_txt = w[4].upper()
                            if "CITY:" in w_txt:
                                city_y0 = w[1] - 5
                            if "PROJECT" in w_txt:
                                city_y1 = w[1] - 5

                        results.append((
                            fitz.Rect(r.x0 + 0.04 * r.width, r.y0 + (city_y0 / pix_h) * r.height,
                                      r.x0 + 0.96 * r.width, r.y0 + (city_y1 / pix_h) * r.height),
                            "signature_line",
                            "City and County of San Francisco Execution Block & Signatures"
                        ))
                        results.append((
                            fitz.Rect(r.x0 + 0.04 * r.width, r.y0 + (city_y1 / pix_h) * r.height,
                                      r.x0 + 0.96 * r.width, r.y0 + 0.92 * r.height),
                            "signature",
                            "Project Sponsor Execution Block & Signatures"
                        ))

                # 4b. Agreement Notices Section
                if "NOTICES" in upper and ("TO CITY:" in upper or "TO PROJECT SPONSOR:" in upper):
                    not_y0 = None
                    not_y1 = pix_h * 0.94
                    for w in words:
                        if "TO CITY" in w[4].upper() or ("NOTICES" in w[4].upper() and not_y0 is None):
                            not_y0 = w[1] - 5
                        if "SEVERABILITY" in w[4].upper():
                            not_y1 = w[1] - 5
                            break
                    if not_y0:
                        results.append((
                            fitz.Rect(r.x0 + 0.04 * r.width, r.y0 + (not_y0 / pix_h) * r.height,
                                      r.x0 + 0.96 * r.width, r.y0 + (not_y1 / pix_h) * r.height),
                            "signature_line",
                            "Agreement Notices Contact Block"
                        ))

                # 4c. Recording Header on Page 1
                if "ASSESSOR-RECORDER" in upper or "WHEN RECORDED" in upper:
                    results.append((
                        fitz.Rect(r.x0 + 0.04 * r.width, r.y0 + (0.06 * r.height),
                                  r.x0 + 0.96 * r.width, r.y0 + (0.36 * r.height)),
                        "signature_line",
                        "Agreement Recording Header & Property Address Block"
                    ))

            # 5. Geotechnical / Structural Review Letters (Haley & Aldrich / DBI Plan Review)
            if "HALEY & ALDRICH" in upper or ("PLAN REVIEW SERVICES" in upper and "SUPERVISOR" in upper):
                for w in words:
                    if "SINCERELY" in w[4].upper():
                        sin_y0 = w[1] - 5
                        sin_y1 = pix_h * 0.96
                        pe_rect = fitz.Rect(
                            r.x0 + 0.15 * r.width,
                            r.y0 + (sin_y0 / pix_h) * r.height,
                            r.x0 + 0.95 * r.width,
                            r.y0 + (sin_y1 / pix_h) * r.height
                        )
                        results.append((pe_rect, "engineer_stamp_signature", "Geotechnical Review Engineer Stamp & Signature"))
                        break
                for w in words:
                    if "APPROVED:" in w[4].upper() or ("DBI" in w[4].upper() and "STAMP" in w[4].upper()):
                        dbi_y0 = w[1] - 15
                        dbi_y1 = pix_h * 0.96
                        dbi_rect = fitz.Rect(
                            r.x0 + 0.10 * r.width,
                            r.y0 + (dbi_y0 / pix_h) * r.height,
                            r.x0 + 0.95 * r.width,
                            r.y0 + (dbi_y1 / pix_h) * r.height
                        )
                        results.append((dbi_rect, "dbi_approval_stamp", "DBI Plan Review Approval Stamp & Signature"))
                        break

            # 6. Fire Service Access Elevator Narrative (The Fire Consultants / Perkins & Will)
            if "FIRE SERVICE ACCESS ELEVATOR" in upper or "FSAE NARRATIVE" in upper:
                # 6a. Cover Sheet: Prepared for Perkins & Will, Prepared by The Fire Consultants
                if "PREPARED FOR" in upper or "PREPARED BY" in upper or "PERKINS" in upper:
                    # Top Logo: The Fire Consultants, Inc.
                    results.append((
                        fitz.Rect(r.x0 + 0.08 * r.width, r.y0 + 0.04 * r.height,
                                  r.x0 + 0.45 * r.width, r.y0 + 0.16 * r.height),
                        "company_logo",
                        "The Fire Consultants Logo on Cover Sheet"
                    ))
                    # Prepared for block & Prepared by block
                    prep_for_y0 = None
                    prep_by_y0 = None
                    for w in words:
                        w_txt = w[4].upper()
                        if "PREPARED" in w_txt:
                            if prep_for_y0 is None:
                                prep_for_y0 = w[1] - 8
                            else:
                                prep_by_y0 = w[1] - 8
                                break
                    if not prep_for_y0:
                        prep_for_y0 = pix_h * 0.55
                    if not prep_by_y0:
                        prep_by_y0 = pix_h * 0.72

                    # Redact Prepared for block (Perkins & Will address)
                    results.append((
                        fitz.Rect(r.x0 + 0.20 * r.width, r.y0 + (prep_for_y0 / pix_h) * r.height,
                                  r.x0 + 0.80 * r.width, r.y0 + (min(prep_by_y0 - 10, prep_for_y0 + pix_h * 0.16) / pix_h) * r.height),
                        "consultant_card",
                        "Narrative Cover Prepared For Block (Perkins & Will)"
                    ))
                    # Redact Prepared by block and address footer (The Fire Consultants, Inc.)
                    results.append((
                        fitz.Rect(r.x0 + 0.05 * r.width, r.y0 + (prep_by_y0 / pix_h) * r.height,
                                  r.x0 + 0.95 * r.width, r.y0 + 0.98 * r.height),
                        "consultant_card",
                        "Narrative Cover Prepared By Block (The Fire Consultants, Inc.)"
                    ))

                # 6b. Execution Page: Conclusion & Professional Engineer Seals & Signatures
                if "CONCLUSION" in upper and any(k in upper for k in ("GAGNON", "SHWALTER", "REVIEWED BY", "P.E.", "CONSULTANTS")):
                    # Find where CONCLUSION narrative text ends
                    conc_end_y = None
                    for w in words:
                        w_txt = w[4].upper()
                        if "REVIEWED" in w_txt or "GAGNON" in w_txt or "SHWALTER" in w_txt or "STAUDER" in w_txt:
                            conc_end_y = w[1] - 40
                            break
                    if not conc_end_y:
                        for w in words:
                            if "CONSULTANTS" in w[4].upper() and w[1] > pix_h * 0.60:
                                conc_end_y = w[1] - 30
                                break
                    if not conc_end_y:
                        conc_end_y = pix_h * 0.62

                    results.append((
                        fitz.Rect(r.x0 + 0.05 * r.width, r.y0 + (conc_end_y / pix_h) * r.height,
                                  r.x0 + 0.95 * r.width, r.y0 + 0.98 * r.height),
                        "engineer_stamp_signature",
                        "Elevator Narrative Conclusion PE Stamp, Signatures & Firm Signoff"
                    ))

            # 7. Fire Flow Analysis Letter (The Fire Consultants / Ms. Ammee Snyder / Perkins & Will)
            if "FIRE FLOW ANALYSIS" in upper or ("FLOW ANALYSIS" in upper and ("SNYDER" in upper or "PERKINS" in upper or "CONSULTANTS" in upper)):
                if ("VIA" in upper or "DEAR" in upper or "BRYANT" in upper) and "PAGE 2" not in upper:
                    # Page 1: Top Logo
                    results.append((
                        fitz.Rect(r.x0 + 0.06 * r.width, r.y0 + 0.03 * r.height,
                                  r.x0 + 0.45 * r.width, r.y0 + 0.15 * r.height),
                        "company_logo",
                        "The Fire Consultants Letterhead Logo"
                    ))
                    # Addressee block (Via E-mail, Ms. Ammee Snyder, Perkins and Will, 2 Bryant Street)
                    addr_y0 = None
                    addr_y1 = None
                    for w in words:
                        w_txt = w[4].upper()
                        if addr_y0 is None and ("VIA" in w_txt or "SNYDER" in w_txt or "AMMEE" in w_txt or "PERKINS" in w_txt):
                            addr_y0 = w[1] - 15
                        if "DEAR" in w_txt or ("SNYDER:" in w_txt):
                            addr_y1 = w[3] + 15
                            break
                    if not addr_y0:
                        addr_y0 = pix_h * 0.14
                    if not addr_y1:
                        addr_y1 = pix_h * 0.36

                    results.append((
                        fitz.Rect(r.x0 + 0.06 * r.width, r.y0 + (addr_y0 / pix_h) * r.height,
                                  r.x0 + 0.94 * r.width, r.y0 + (addr_y1 / pix_h) * r.height),
                        "consultant_card",
                        "Fire Flow Letter Addressee & Recipient Block (Ms. Ammee Snyder / Perkins & Will)"
                    ))
                    # Bottom website footer
                    results.append((
                        fitz.Rect(r.x0 + 0.50 * r.width, r.y0 + 0.94 * r.height,
                                  r.x0 + 0.95 * r.width, r.y0 + 0.99 * r.height),
                        "pii_term",
                        "The Fire Consultants Website Footer"
                    ))
                elif "PAGE 2" in upper or ("PAGE" in upper and "SNYDER" in upper):
                    # Page 2 header line: MS. AMMEE SNYDER only
                    snyder_y0 = None
                    snyder_y1 = None
                    snyder_x0 = None
                    snyder_x1 = None
                    for w in words:
                        w_txt = w[4].upper()
                        if w[1] < pix_h * 0.15 and ("MS." in w_txt or "AMMEE" in w_txt or "SNYDER" in w_txt):
                            if snyder_y0 is None:
                                snyder_y0 = w[1] - 5
                                snyder_x0 = w[0] - 5
                            snyder_y1 = max(snyder_y1 or 0, w[3] + 5)
                            snyder_x1 = max(snyder_x1 or 0, w[2] + 5)
                    if snyder_y0 and snyder_x0:
                        results.append((
                            fitz.Rect(r.x0 + (snyder_x0 / pix_w) * r.width,
                                      r.y0 + (snyder_y0 / pix_h) * r.height,
                                      r.x0 + (snyder_x1 / pix_w) * r.width,
                                      r.y0 + (snyder_y1 / pix_h) * r.height),
                            "pii_term",
                            "Fire Flow Letter Page 2 Header (Ms. Ammee Snyder)"
                        ))

            # 8. SFFD Water Flow Information Request Forms
            if "SAN FRANCISCO FIRE DEPARTMENT" in upper and ("WATER FLOW" in upper or "BUREAU OF FIRE PREVENTION" in upper):
                # 8a. Applicant contact information block (Brian Gagnon, Mike Chee, Trammell Crow Company, etc.)
                app_y0 = None
                app_y1 = None
                for w in words:
                    w_txt = w[4].upper()
                    if ("CONTACT" in w_txt or "PERSON:" in w_txt or "DATE:" in w_txt) and app_y0 is None:
                        app_y0 = w[1] - 15
                    if "ADDRESS FOR WATER" in w_txt or "WATER FLOW INFORMATION:" in w_txt or "CROSS STREETS" in w_txt:
                        app_y1 = w[1] - 10
                        break
                if not app_y0:
                    app_y0 = pix_h * 0.28
                if not app_y1:
                    app_y1 = pix_h * 0.38

                results.append((
                    fitz.Rect(r.x0 + 0.06 * r.width, r.y0 + (app_y0 / pix_h) * r.height,
                              r.x0 + 0.94 * r.width, r.y0 + (app_y1 / pix_h) * r.height),
                    "consultant_card",
                    "SFFD Water Flow Form Applicant & Owner Contact Block"
                ))

                # 8b. Staff flow data signature / forwarded line
                staff_y0 = None
                staff_y1 = None
                for w in words:
                    w_txt = w[4].upper()
                    if ("PROVIDED" in w_txt or "BY:" in w_txt) and w[1] > pix_h * 0.70:
                        staff_y0 = w[1] - 10
                        staff_y1 = w[3] + 25
                        break
                if not staff_y0:
                    staff_y0 = pix_h * 0.82
                    staff_y1 = pix_h * 0.88

                results.append((
                    fitz.Rect(r.x0 + 0.20 * r.width, r.y0 + (staff_y0 / pix_h) * r.height,
                              r.x0 + 0.94 * r.width, r.y0 + (staff_y1 / pix_h) * r.height),
                    "signature_line",
                    "SFFD Staff Signature & Date Block"
                ))

            # ------------------------------------------------------------------
            # Layer 2: Term-Level OCR Detection for Names, License Numbers, Entities
            # ------------------------------------------------------------------
            for idx, w in enumerate(words):
                w_clean = "".join(c for c in w[4] if c.isalnum()).upper()
                if not w_clean or len(w_clean) < 3:
                    continue

                if w_clean in always_terms:
                    wb = _map_rel_box(r, pix_w, pix_h, w[0], w[1], w[2], w[3], pad=3.0)
                    results.append((wb, "pii_term", f"Subdoc Term ({w[4]})"))
                elif idx + 1 < len(words):
                    w2_clean = w_clean + " " + "".join(c for c in words[idx + 1][4] if c.isalnum()).upper()
                    if w2_clean in always_terms:
                        wb = _map_rel_box(r, pix_w, pix_h, w[0], min(w[1], words[idx + 1][1]),
                                          words[idx + 1][2], max(w[3], words[idx + 1][3]), pad=3.0)
                        results.append((wb, "pii_term", f"Subdoc Term ({w[4]} {words[idx + 1][4]})"))
                    elif idx + 2 < len(words):
                        w3_clean = w2_clean + " " + "".join(c for c in words[idx + 2][4] if c.isalnum()).upper()
                        if w3_clean in always_terms:
                            wb = _map_rel_box(r, pix_w, pix_h, w[0], min(w[1], words[idx + 1][1], words[idx + 2][1]),
                                              words[idx + 2][2], max(w[3], words[idx + 1][3], words[idx + 2][3]), pad=3.0)
                            results.append((wb, "pii_term", f"Subdoc Term ({w[4]} {words[idx + 1][4]} {words[idx + 2][4]})"))

    return results


def find_native_licensing_and_signatures(page: fitz.Page) -> List[Tuple[fitz.Rect, str, str]]:
    """
    Detect native vector text blocks for professional licensing cards, signatures, and stamps.
    (e.g. Kent Mendenhall Landscape Architect card, Christopher Diggs seal, James Pole card).
    """
    results: List[Tuple[fitz.Rect, str, str]] = []

    # 1. Professional Licensing text blocks (Kent Mendenhall / Landscape Architect / PE / Irrigator)
    for b in page.get_text("blocks"):
        b_txt = b[4].strip()
        lines = [l.strip() for l in b_txt.splitlines() if l.strip()]
        if 1 <= len(lines) <= 6:
            b_upper = b_txt.upper()
            has_title = any(t in b_upper for t in (
                "LANDSCAPE ARCHITECT", "PROFESSIONAL ENGINEER", "REGISTERED ARCHITECT",
                "CIVIL ENGINEER", "STRUCTURAL ENGINEER", "LICENSED IRRIGATOR",
            ))
            has_lic = any(l in b_upper for l in (
                "LIC. #", "LIC #", "TEXAS LIC", "CALIFORNIA LIC", "REGISTRATION #",
                "REG. #", "L.I.C.", "LICENSE #", "LICENCE #", "EXP.", "EXPIRES",
            ))
            if has_title or has_lic:
                bx0, by0, bx1, by1 = b[:4]
                bw = abs(bx1 - bx0)
                bh = abs(by1 - by0)
                if min(bw, bh) <= 120 and max(bw, bh) <= 300:
                    r = fitz.Rect(bx0 - 3, by0 - 3, bx1 + 3, by1 + 3)
                    results.append((r, "professional_card", f"Professional Licensing Card ({lines[0]})"))

    # 2. Whole-Card Christopher Diggs Irrigator Seal & Signature
    rot = page.rotation % 360
    mb = page.mediabox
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
        results.append((unrot_seal, "stamp", "Christopher Diggs Licensed Irrigator Seal & Signature"))

    # 3. Whole-Card James Pole Landscape/Irrigation Consulting Card & Compass Logo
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
        results.append((unrot_card, "company", "James Pole Consulting Card & Compass Logo"))

    # 4. Cover Sheet Architectural Wordmarks / Firm Logos (e.g. Perkins&Will on Page 1)
    for img in page.get_images():
        for r in page.get_image_rects(img[0]):
            # Large banner wordmark at top-left margin (e.g. Perkins&Will)
            if r.x0 < 350 and r.y0 < 300 and 600 <= r.width <= 800 and 70 <= r.height <= 140:
                results.append((fitz.Rect(r.x0 - 2, r.y0 - 2, r.x1 + 2, r.y1 + 2), "company_logo", "Perkins&Will Logo Banner"))
            # Bottom footer firm wordmark (e.g. Perkins&Will bottom right)
            elif r.x0 > 2500 and r.y0 > 1950 and 250 <= r.width <= 400 and 30 <= r.height <= 70:
                results.append((fitz.Rect(r.x0 - 2, r.y0 - 2, r.x1 + 2, r.y1 + 2), "company_logo", "Perkins&Will Footer Logo"))

    return results
