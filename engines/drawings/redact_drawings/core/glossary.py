"""
Glossary of protected construction terms and semantic filtering logic.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Set

from . import config

# Words proving "number + word + suffix" is a DIMENSION, not an address.
NON_ADDRESS: Set[str] = {
    "feet", "foot", "ft", "inch", "inches", "square", "sq", "sf", "lbs", "lb",
    "gauge", "ga", "degrees", "percent", "days", "day", "hours", "hour",
    "minimum", "maximum", "min", "max", "each", "side", "sides", "coats",
    "layers", "thick", "wide", "high",
}

STREET_SUFFIX = (
    r"street|st|avenue|ave|boulevard|blvd|road|rd|drive|dr|lane|ln|"
    r"court|ct|circle|cir|parkway|pkwy|highway|hwy|terrace|trail|"
    r"expressway|expwy|plaza|way|place|row"
)

# STRONG = legal entity marker, essentially never appears in spec prose.
CO_STRONG = (
    r"(?i:Inc|Incorporated|LLC|L\.L\.C|LLP|L\.L\.P|LP|L\.P|L\.P\.|Ltd|Limited|Corp|"
    r"Corporation|PLLC|PLC)"
)
# SOFT = descriptive practice words; common in prose, so MEDIUM confidence only.
CO_SOFT = (
    r"(?i:Associates|Partners|Group|Studio|Studios|Design|Designs|Architects|"
    r"Architecture|Engineering|Engineers|Consultants|Consulting|Solutions|"
    r"Holdings|Enterprises|Contractors|Builders|Management|Planners|Surveyors)"
)
# Words that start a PHRASE, never a firm name ("PREPARED BY <firm>").
CO_LEAD_STOP = (
    r"(?i:prepared|by|for|from|the|and|of|issued|designed|drawn|checked|"
    r"copyright|project|client|owner|architect|engineer|consultant|sheet|"
    r"contact|attn|attention|approved|reviewed|see|per|date)"
)

STATES = (
    r"A[LKZR]|C[AOT]|D[CE]|FL|GA|HI|I[ADLN]|K[SY]|LA|M[ADEINOST]|"
    r"N[CDEHJMVY]|O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AT]|W[AIVY]|"
    r"AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT|"
    r"AP|AR|AS|BR|CG|CH|DD|DL|DN|GA|GJ|HP|HR|JH|JK|KA|KL|LA|LD|MH|ML|MN|MP|MZ|NL|OD|PB|PY|RJ|SK|TN|TR|TS|UK|UP|UT|WB"
)
STATE_NAMES = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|"
    r"Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|"
    r"Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|"
    r"Nebraska|Nevada|New\s+Hampshire|New\s+Jersey|New\s+Mexico|New\s+York|"
    r"North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s+Island|"
    r"South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|"
    r"West\s+Virginia|Wisconsin|Wyoming|"
    r"Ontario|Quebec|British\s+Columbia|Alberta|Manitoba|Saskatchewan|Nova\s+Scotia|New\s+Brunswick|"
    r"Maharashtra|Karnataka|Tamil\s+Nadu|Delhi|Uttar\s+Pradesh|Gujarat|Telangana|Kerala|"
    r"Andhra\s+Pradesh|West\s+Bengal|Rajasthan|Haryana|Punjab|Bihar|Madhya\s+Pradesh|Goa"
)
AMBIGUOUS_STATE_ABBREVIATIONS = {"in", "me", "or", "ok", "hi", "id"}

# =============================================================================
#  PROTECTED GLOSSARY -- these can NEVER be redacted
# =============================================================================

PROTECTED: Set[str] = {
    # sheet / document vocabulary
    "sheet", "sheets", "drawing", "drawings", "specification", "specifications",
    "plan", "plans", "detail", "details", "section", "sections", "schedule",
    "schedules", "legend", "note", "notes", "general", "typical", "revision",
    "issue", "cover", "index", "key", "scale", "north", "level", "building",
    "buildings", "floor", "ceiling", "roof", "wall", "walls", "partition",
    "door", "doors", "window", "windows", "frame", "hardware", "finish",
    "finishes", "equipment", "furniture", "fixture", "millwork", "casework",
    "cabinet", "countertop", "elevation", "elevations", "enlarged", "diagram",
    "axonometric", "isometric", "keynote",
    # trades / systems
    "architectural", "structural", "mechanical", "electrical", "plumbing",
    "civil", "landscape", "interior", "hvac", "sprinkler", "fire", "alarm",
    "lighting", "power", "data", "telecom", "security", "acoustical",
    "audiovisual", "signage",
    # standards bodies -- public, must survive
    "ibc", "ifc", "nfpa", "ansi", "astm", "osha", "epa", "icc", "ada", "tas",
    "tdlr", "awi", "tcna", "gana", "mpi", "nema", "neca", "cri", "sgcc", "aia",
    "csi", "wdma", "bhma", "dhi", "sdi", "awpa", "ashrae", "ul", "code",
    "codes", "standard", "standards", "accessibility", "occupancy", "egress",
    "exit", "exits", "occupant", "load", "sprinklered", "assembly", "rating",
    "rated", "reflected", "types", "information", "life", "safety",
    # words naive NER loves to mis-flag as PERSON / ORG / GPE
    "microwave", "refrigerator", "dishwasher", "customer", "showcase", "trash",
    "progress", "print", "permit", "bidding", "construction", "contractor",
    "architect", "owner", "tenant", "subcontractor", "manufacturer",
    "installer", "supplier", "valid", "not", "for", "training", "conference",
    "collaboration", "lobby", "reception", "storage", "kitchen", "dining",
    "cafe", "pantry", "lounge", "shower", "locker", "restroom", "stair",
    "elevator", "corridor", "vestibule", "mothers", "prayer", "brainstorm",
    "hybrid", "solo", "duo", "booth", "gym", "fitness", "community", "social",
    "heart", "focus", "process", "open", "office", "lab", "labs", "laboratory",
    "garage", "mail", "copy", "janitor", "recording", "studio", "phone",
    "desk", "bench", "dark", "room", "terrace", "huddle", "touchdown", "quiet", "wellness",
    # materials
    "gypsum", "concrete", "steel", "aluminum", "aluminium", "wood", "glass",
    "carpet", "tile", "stone", "quartz", "laminate", "plywood", "melamine",
    "insulation", "sealant", "grout", "mortar", "paint", "primer", "veneer",
    "acrylic", "vinyl", "rubber", "brick", "masonry", "plaster", "membrane",
    "gasket", "caulk", "epoxy",
    # units / abbreviations
    "min", "max", "typ", "clr", "eq", "aff", "afg", "ost", "unless", "noted",
    "otherwise", "verify", "field", "south", "east", "west", "true", "grade",
    "above", "below",
}


def norm(s: str) -> str:
    """Case / whitespace / punctuation insensitive key."""
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.strip(" .,;:()[]-_/\\")


def protected(phrase: str) -> bool:
    """True if this phrase must never be redacted."""
    if phrase.startswith(("RASTER_LOGO:", "MAP_IMAGE:", "STAMP:", "CONSULTANT_BLOCK:")):
        return False
    if re.search(r"\b(?:Perkins\s*(?:&|\+|and)?\s*Will|Harwood(?:\s+District)?|Harry\s+Hines|JJA|Nancy\s+J\.?\s+Esgano)\b", phrase, re.IGNORECASE):
        return False
    n = norm(phrase)
    if not n:
        return True
    if any(norm(x) == n for x in config.NEVER_REDACT):
        return True
    # A dotted/dashed phone number is all-digits-and-dots, so it would be
    # swallowed by the dimension guard below. Exempt it explicitly.
    if re.fullmatch(r"(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}",
                    phrase.strip()):
        return False
    # ZIP / PIN codes (5-digit, 5+4, 6-digit) must not be swallowed by dimension guard
    if re.fullmatch(r"\b(?:\d{5}-\d{4}|\d{5}|\d{6})\b", phrase.strip()):
        return False
    # Firm registration numbers (e.g. F-1290) must not be swallowed by sheet ref guard
    if re.fullmatch(r"\bF\-\d{3,6}\b", phrase.strip(), re.IGNORECASE):
        return False
    # dimensions / ratios / fractions:  3' - 6",  1/2",  1:150,  24" O.C.
    if re.fullmatch(r"[\d\s'\"/:.\-x\u00d7%\u00b0\u00f8&+()]+", phrase.strip()):
        return True
    # sheet references:  1A-601,  A2.04
    if re.fullmatch(r"[0-9]*[A-Z]{0,2}[0-9]*[\-.][0-9A-Z.\-]+", phrase.strip()):
        return True
    words = re.findall(r"[A-Za-z]{2,}", phrase)
    return bool(words) and all(w.lower() in PROTECTED for w in words)


def semantic_ok(text: str, cat: str, line: str) -> bool:
    """Category-specific sanity checks applied AFTER a regex fires."""
    toks = {w.lower() for w in re.findall(r"[A-Za-z]+", text)}

    if cat in ("city_state_zip", "full_address"):
        if toks & NON_ADDRESS:
            return False
        if not re.search(r"\b(?:\d{5}(?:-\d{4})?|\d{6})\b", text):
            state = re.split(r"[,\s]+", text.strip())[-1].lower()
            if (state in AMBIGUOUS_STATE_ABBREVIATIONS
                    and not re.search(r"\b(?:LOCATION|ADDRESS|SITE)\s*:", line, re.I)):
                return False

    if cat in ("street_address", "full_address"):
        if toks & NON_ADDRESS:          # "20 square feet" is not an address
            return False
        w = text.split()
        if len(w) < 3 or not re.match(r"^[A-Z0-9]", w[1]):
            return False

    if cat == "pin_code":
        if toks & NON_ADDRESS:
            return False

    if cat in ("possible_person", "company_descriptive"):
        if len(line) > 70:              # sentence-length = spec prose
            return False
        if re.search(re.escape(text) + r"\s*:", line):   # "Associated Services:"
            return False

    if cat == "project_number" and re.fullmatch(r"[0-9]+[A-Z]-[0-9]+", text):
        return False                    # 1A-601 is a sheet ref

    if cat == "project_name":
        if len(text) < 3 or text.endswith(":"):
            return False

    if cat in ("labelled_person", "role_value"):
        if text.lower() in ("n/a", "none", "no", "rev", "date", "scale", "sheet", "noted", "aff", "typ", "clr"):
            return False

    if cat in ("labelled_company", "company_value"):
        if text.lower() in ("n/a", "none", "no", "date", "scale", "sheet"):
            return False

    return True

