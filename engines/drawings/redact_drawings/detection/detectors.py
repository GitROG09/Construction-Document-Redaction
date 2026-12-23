"""
Regex detectors for sensitive text extraction.
"""

from __future__ import annotations

import re
from typing import List, Tuple, Sequence

from ..core.glossary import (
    CO_STRONG,
    CO_SOFT,
    CO_LEAD_STOP,
    STREET_SUFFIX,
    STATES,
    STATE_NAMES,
)


def _i(p: str) -> re.Pattern:
    return re.compile(p, re.IGNORECASE)


ROLE_PERSON_PREFIXES = (
    r"DESIGNED\s+BY|DESINGED\s+BY|DESIGN\s+BY|DSGN\s+BY|DESIGN|"
    r"DRAWN\s+BY|DRAWN|DWN\s+BY|DWN|DRWN\s+BY|"
    r"CHECKED\s+BY|CHECKED|CHK\s+BY|CHK|CHECKER|CHKD\s+BY|"
    r"APPROVED\s+BY|APPROVED|APPR\s+BY|APPR|APP\s+BY|"
    r"REVIEWED\s+BY|REVIEWED|REV\s+BY|REVR|"
    r"DRAFTED\s+BY|DRAFTED|DFT\s+BY|"
    r"CAD\s+BY|CADD\s+BY|BIM\s+BY|MODELLED\s+BY|MODELED\s+BY|"
    r"PROJECT\s+MANAGER|PROJECT\s+ARCHITECT|PROJECT\s+LEAD|PROJECT\s+DIRECTOR|PROJECT\s+ENGINEER|"
    r"LEAD\s+ARCHITECT|LEAD\s+ENGINEER|ARCHITECT\s+OF\s+RECORD|ENGINEER\s+OF\s+RECORD|AOR|EOR|"
    r"PRINCIPAL\s+IN\s+CHARGE|PARTNER\s+IN\s+CHARGE|PIC|PRINCIPAL|PARTNER|"
    r"PREPARED\s+BY|SUBMITTED\s+BY|ISSUED\s+BY|SEALED\s+BY|SIGNED\s+BY|AUTHOR|"
    r"CONTACT|ATTN|ATTENTION|REGISTRANT'?S?\s+NAME"
)

COMPANY_ROLE_PREFIXES = (
    r"ARCHITECT(?:\s+OF\s+RECORD)?|ARCHITECTS|ASSOCIATE\s+ARCHITECT|EXECUTIVE\s+ARCHITECT|"
    r"ENGINEER|ENGINEERS|CONSULTING\s+ENGINEER|STRUCTURAL\s+ENGINEER|CIVIL\s+ENGINEER|MEP\s+ENGINEER|"
    r"CONSULTANT|CONSULTANTS|PROJECT\s+CONSULTANTS?|"
    r"OWNER(?:\s+PROJECT\s+MANAGER)?|OWNER'?S?\s+REP(?:RESENTATIVE)?|"
    r"CLIENT|TENANT|DEVELOPER|LANDLORD|AGENCY|AUTHORITY|"
    r"CONTRACTOR|GENERAL\s+CONTRACTOR|BUILDER|CONSTRUCTION\s+MANAGER|CM|"
    r"INTERIOR\s+DESIGN|LANDSCAPE\s+ARCHITECT|SURVEYOR|GEOTECHNICAL|"
    r"FIRM|COMPANY|ORGANIZATION"
)

DETECTORS: List[Tuple[str, str, re.Pattern]] = [
    # ---------- HIGH: structurally unambiguous ----------
    ("email", "high",
     re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),

    ("url", "high",
     _i(r"\b(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")),

    ("phone", "high",
     re.compile(r"(?<!\d)(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)")),

    ("phone", "high",
     _i(r"\b(?:p|t|f|ph|tel|fax|phone|mobile|cell)\s*[:.]?\s*"
        r"\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b")),

    # CAD / cloud paths (may contain spaces + brackets)
    ("cad_file_path", "high",
     _i(r"(?:Autodesk\s+Docs|BIM\s*360|ACC|[A-Z]:\\|\\\\[A-Za-z0-9_\-]+)"
        r"[^\n]{0,240}?\.(?:rvt|dwg|dgn|nwd|nwc|ifc|pln|skp)\b")),
    ("cad_file_path", "high",
     _i(r"[A-Za-z0-9][A-Za-z0-9 ()._\-]{2,120}\.(?:rvt|dwg|dgn|nwd|nwc|ifc)\b")),

    ("licence_number", "high",
     _i(r"\b(?:registration|licen[cs]e|licen[cs]ed|reg\.?|lic\.?|seal|stamp|"
        r"certificate)\s*(?:no\.?|number|#)?\s*[:\-]?\s*[A-Z]{0,3}\s*\d{3,8}\b")),

    ("project_number", "high",
     re.compile(r"\b\d{2}\.\d{4,6}\.\d{2}\b|\b(?:Project|Job|Comm(?:ission)?|Order|Contract)\s*"
                r"(?:No\.?|Number|ID|#)\s*[:\-]?\s*[A-Z0-9#.\-]{3,24}\b", re.I)),

    ("project_name", "high",
     _i(r"\b(?:PROJECT\s+NAME|PROJECT\s+TITLE|PROJECT\s+DESC(?:RIPTION)?|"
        r"PROJECT\s+IDENTIFICATION|BUILDING\s+NAME|FACILITY\s+NAME)\s*[:\-]\s*"
        r"([A-Za-z0-9&.,' \-]{3,120})")),

    ("labelled_person", "high",
     re.compile(rf"\b(?:{ROLE_PERSON_PREFIXES})\s*[:\-]?\s*"
                r"([A-Z][A-Za-z0-9.'\-]+(?:\s+[A-Z][A-Za-z0-9.'\-]+){1,3}|[A-Z]{1,5}|[A-Z]\.(?:[A-Z]\.)+)\b",
                re.IGNORECASE)),

    ("labelled_company", "high",
     _i(rf"\b(?:{COMPANY_ROLE_PREFIXES})\s*[:\-]?\s*"
        rf"([A-Z][A-Za-z0-9&.,'\- ]{{0,60}}?[A-Za-z0-9&'\-])(?=\s*$|[\n,;])")),

    # Company with a LEGAL entity suffix.
    ("company_legal", "high",
     re.compile(rf"\b((?!{CO_LEAD_STOP}\b)[A-Z][A-Za-z0-9&.'\-]*(?:\s+(?:(?:and|of|the|for)\s+)?[A-Z&][A-Za-z0-9&.'\-]*){{0,5}}"
                rf",?\s+(?:{CO_STRONG})\.?)(?!\s*:)(?=\W|$)")),

    # Perkins & Will brand and corporate entity variants (case-insensitive)
    ("company_brand", "high",
     _i(r"\bPerkins\s*(?:&|\+|and)?\s*Will\b")),

    # Harwood District and development entity variants (case-insensitive)
    ("company_brand", "high",
     _i(r"\bHarwood\s*(?:District|International|No\.?\s*\d+|PropCo)?\b")),

    # Full one-line address: street number + street name + suffix + [unit] + city + state + [zip/pin]
    ("full_address", "high",
     re.compile(r"\b\d{1,6}\s+(?:[NSEW]\.?|North|South|East|West|Northeast|"
                r"Northwest|Southeast|Southwest)?\s*"
                r"[A-Z0-9][A-Za-z0-9'\-]*(?:\s+[A-Z0-9][A-Za-z0-9'\-]*){0,4}\s+"
                rf"(?:{STREET_SUFFIX})\b\.?"
                r"(?:\s+(?:Northeast|Northwest|Southeast|Southwest|North|South|East|West|NE|NW|SE|SW|N|S|E|W)\b\.?)?"
                r"(?:\s*,?\s*(?:Suite|Ste|Unit|Apt|#|Bldg|Floor|Fl)\.?\s*[A-Za-z0-9\-]+)?"
                r"(?:,\s*|\s+)[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}"
                rf"(?:,\s*|\s+)(?:{STATE_NAMES}|{STATES})\b\.?"
                r"(?:\s+(?:\d{5}-\d{4}|\d{6}|\d{5}|[A-Z]\d[A-Z]\s*\d[A-Z]\d)\b)?",
                re.IGNORECASE)),

    ("street_address", "high",
     re.compile(r"\b\d{1,6}\s+(?:[NSEW]\.?|North|South|East|West|Northeast|"
                r"Northwest|Southeast|Southwest)?\s*"
                r"[A-Z0-9][A-Za-z0-9'\-]*(?:\s+[A-Z0-9][A-Za-z0-9'\-]*){0,4}\s+"
                rf"(?:{STREET_SUFFIX})\b\.?"
                r"(?:\s+(?:Northeast|Northwest|Southeast|Southwest|North|South|East|West|NE|NW|SE|SW|N|S|E|W)\b\.?)?"
                r"(?:\s*,?\s*(?:Suite|Ste|Unit|Apt|#|Bldg|Floor|Fl)\.?\s*[A-Za-z0-9\-]+)?",
                re.IGNORECASE)),

    ("street_name", "high",
     re.compile(r"\b[A-Z][A-Z'\-]*(?:\s+[A-Z][A-Z'\-]*){0,4}\s+"
                r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|"
                r"Lane|Ln|Court|Ct|Circle|Cir|Parkway|Pkwy|Highway|Hwy|"
                r"Terrace|Trail|Place|Pl|Way)\b"
                r"(?:\s+(?:Northeast|Northwest|Southeast|Southwest|North|South|East|West|NE|NW|SE|SW|N|S|E|W)\b\.?)?",
                re.IGNORECASE)),

    # Letter-spaced street name: e.g. "H A R W O O D   S T R E E T", "H A R R Y   H I N E S   B L V D ."
    ("letter_spaced_street", "high",
     re.compile(
         r"\b(?:(?:[A-Z]\s+){2,}|[A-Z][A-Za-z0-9'\-]+\s+){1,6}"
         r"(?:S\s*T\s*R\s*E\s*E\s*T|B\s*L\s*V\s*D(?:\s*\.)?|"
         r"A\s*V\s*E(?:\s*N\s*U\s*E)?(?:\s*\.)?|R\s*O\s*A\s*D|D\s*R(?:\s*I\s*V\s*E)?(?:\s*\.)?|"
         r"L\s*A\s*N\s*E|P\s*K\s*W\s*Y|P\s*A\s*R\s*K\s*W\s*A\s*Y|W\s*A\s*Y|"
         r"C\s*O\s*U\s*R\s*T|C\s*T(?:\s*\.)?|C\s*I\s*R\s*C\s*L\s*E|C\s*I\s*R(?:\s*\.)?|"
         r"T\s*E\s*R\s*R\s*A\s*C\s*E|P\s*L\s*A\s*C\s*E|P\s*L(?:\s*\.)?|H\s*W\s*Y(?:\s*\.)?|H\s*I\s*G\s*H\s*W\s*A\s*Y)\b",
         re.IGNORECASE
     )),

    ("po_box", "high", _i(r"\bP\.?\s*O\.?\s*Box\s+\d{1,7}\b")),

    # Explicit / Labeled Address: e.g. "Address: 1806 Emmet St, Charlottesville, VA"
    ("labelled_address", "high",
     _i(r"\b(?:(?:PROJECT|SITE|PROPERTY|BUILDING|MAILING|OFFICE)\s+)?ADDRESS\s*[:\-]\s*"
        r"([A-Za-z0-9#.,' \-]{5,120})")),

    # Standalone or Labeled Suite/Floor line (e.g. "Suite M-2100 LB 32")
    ("suite_line", "high",
     _i(r"^\s*(?:Suite|Ste|Unit|Floor)\b\.?\s*\#?\s*"
        r"(?:[A-Za-z]?\d{1,5}[A-Za-z]?|[A-Za-z])(?:\s+LB\s+\d+)?\s*$")),

    ("suite_lb_line", "high",
     re.compile(r"\b(?:Suite|Ste)\.?\s+[A-Za-z0-9\-]+(?:\s+LB\s+\d+)?\b", re.IGNORECASE)),

    # Firm / Professional Registration Number (e.g. F-1290, TBPE Firm #1234)
    ("firm_registration_number", "high",
     re.compile(r"\b(?:TBPE|TBELS|TBPELS|BOARD|FIRM|REGISTRATION|REG|LIC)\s*(?:NO\.?|#)?\s*[:\-]?\s*[A-Z0-9\-]{3,10}\b|\bF\-\d{3,6}\b", re.IGNORECASE)),

    # City, State, and ZIP/PIN combinations -- HIGH confidence for complete redaction
    ("city_state_zip", "high",
     re.compile(rf"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){{0,2}}(?:,\s*|\s+)(?:{STATE_NAMES})\s+"
                rf"(?:\d{{5}}-\d{{4}}|\d{{6}}|\d{{5}}|[A-Z]\d[A-Z]\s*\d[A-Z]\d)\b)\b", re.IGNORECASE)),

    ("city_state_zip", "high",
     re.compile(rf"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){{0,2}}(?:,\s*|\s+)(?:{STATES})\s+"
                rf"(?:\d{{5}}-\d{{4}}|\d{{6}}|\d{{5}}|[A-Z]\d[A-Z]\s*\d[A-Z]\d)\b)\b")),

    ("city_state_zip", "high",
     re.compile(rf"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){{0,2}},\s*(?:{STATE_NAMES}|{STATES})\b)\b", re.IGNORECASE)),

    # Standalone or Labeled Postal / PIN codes
    ("pin_code", "high",
     _i(r"\b(?:PIN(?:\s*CODE)?|ZIP(?:\s*CODE)?|POSTAL(?:\s*CODE)?)\s*[:#\-]?\s*"
        r"(\d{5}-\d{4}|\d{6}|\d{5}|[A-Z]\d[A-Z]\s*\d[A-Z]\d)\b")),

    ("pin_code", "high",
     re.compile(r"\b\d{5}-\d{4}\b")),

    # ---------- MEDIUM: a human should glance ----------

    ("company_descriptive", "medium",
     re.compile(rf"\b((?!{CO_LEAD_STOP}\b)[A-Z][A-Za-z0-9&.'\-]*(?:\s+[A-Z&][A-Za-z0-9&.'\-]*){{0,3}}"
                rf"\s+(?:{CO_SOFT})(?:(?:\s*,?\s*(?:(?i:and)|&)\s*|\s+)(?:{CO_SOFT}))*"
                rf"(?:,?\s+(?:{CO_STRONG})\.?)?)(?!\s*:)(?=\W|$)")),

    ("copyright", "medium",
     _i(r"(?:[\xa9\u00a9\ufffd]|(?:\(c\))|copyright)\s*(?:[0-9]{4}\s+)?([A-Za-z0-9&.,' \-]{2,80})")),

    # ---------- LOW: noisy on purpose, never auto-applied ----------
    ("possible_person", "low",
     re.compile(r"\b([A-Z][a-z]{1,15}\s+(?:[A-Z]\.\s+)?[A-Z][a-z]{1,15})\b")),
]


def _char_spaced(token: str) -> str:
    """Allow optional whitespace between letters to match CAD wide kerning/letter-spacing."""
    if len(token) <= 1:
        return re.escape(token)
    return r"[\s\u00a0]*".join(re.escape(c) for c in token)


def compile_terms(terms: Sequence[str]) -> List[re.Pattern]:
    """Whitespace-tolerant, kerning-tolerant, word-boundary-anchored patterns."""
    out = []
    for t in terms:
        t = t.strip()
        if not t:
            continue
        # If term is a Perkins & Will variant, compile flexible pattern matching all variations
        if re.search(r"Perkins\s*(?:&|\+|and)?\s*Will", t, re.IGNORECASE):
            out.append(re.compile(r"(?<![A-Za-z0-9])P[\s\u00a0]*e[\s\u00a0]*r[\s\u00a0]*k[\s\u00a0]*i[\s\u00a0]*n[\s\u00a0]*s\s*(?:&|\+|and)?\s*W[\s\u00a0]*i[\s\u00a0]*l[\s\u00a0]*l(?![A-Za-z0-9])", re.IGNORECASE))
            continue

        # For terms containing & or +, allow optional/flexible spacing and symbol equivalence
        if "&" in t or "+" in t:
            parts = re.split(r"(\s+|[&+])", t)
            sub_patterns = []
            for p in parts:
                if not p or p.isspace():
                    continue
                if p in ("&", "+"):
                    sub_patterns.append(r"[\s\u00a0]*(?:&|\+|and)[\s\u00a0]*")
                else:
                    sub_patterns.append(_char_spaced(p))
            body = "".join(sub_patterns)
        else:
            body = r"[\s\u00a0]+".join(_char_spaced(p) for p in t.split())

        lead = r"(?<![A-Za-z0-9])" if re.match(r"[A-Za-z0-9]", t) else ""
        tail = r"(?![A-Za-z0-9])" if re.search(r"[A-Za-z0-9]$", t) else ""
        out.append(re.compile(lead + body + tail, re.IGNORECASE))
    return out

