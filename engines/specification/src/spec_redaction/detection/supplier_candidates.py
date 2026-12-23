"""Shared organization and trademark candidate patterns."""
import re
from functools import lru_cache
from typing import Dict, List, Match, Optional, Sequence
from ..models.document import Span
from ..llm.hardening import is_generic_role_label

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None


ORGANIZATION_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&'.\-]*(?:[ \t]+|,[ \t]*|[ \t]*\([A-Za-z0-9&'./\-]+\)[ \t]*)){1,6}"
    r"(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LP|LLP|Incorporated)"
    r"(?=[\s;,.)]|$)"
)
TRADEMARK_PATTERN = re.compile(
    r"(?<![\w.-])(?:[A-Z][\w\-]*[ \t]+){0,3}[\w\-]+[®™]"
)
KNOWN_MANUFACTURER_PATTERN = re.compile(
    r"\b(?:"
    r"Hilti|Sika|CETCO|MeadowBurke|Tremco|Pecora|Bomanite|Gro[- ]Power|Nicolon|"
    r"Aquatrols|Ames|Febco|Hersey|Clow|Fernco|Fortifiber|PROSOCO|W\.?\s*R\.?\s*Meadows|"
    r"Simpson\s+Strong[- ]Tie|American\s+Hydrotech|Wooster\s+Products|Neogard|Ametco|"
    r"Rangine|Verco|Viance|McNichols|ASC\s+Pacific|LymTal\s+International|Lochinvar|"
    r"NIBCO|Watts|Cooper\s+Wheelock|Badger[- ]Powhatan|Bobrick|ThyCurb|Headed\s+Reinforcement|"
    r"NMB\s+Splice\s+Sleeve|Powers\s+Fasteners|Xypex|American\s+Safety\s+Tread|L\.\s*M\.\s*Scofield|"
    r"Rawlplug|Associated\s+Concrete\s+Products|Christy\s+Concrete\s+Products|Mueller|"
    r"M&H\s+Valve|Crane|Cla[- ]Val|Grace\s+Construction\s+Products|BASF|"
    r"L&M\s+Construction\s+Chemicals|Euclid\s+Chemical|Armstrong\s+World\s+Industries|"
    r"Atlas\s+Roofing|AGM\s+Industries|Acoustical\s+Surfaces|Advanced\s+Thermal|"
    r"Alusuisse\s+Composites|Armorcast\s+Products|Tru[- ]Weld"
    r")\b",
    re.I,
)
TECHNICAL_TERM_PATTERN = re.compile(
    r"\b(?:"
    # Building codes and standard development organizations
    r"ASTM|ANSI|ISO|UL|FM|NFPA|ASHRAE|CDPH|ACI|AWS|PCI|IBC|ADA|ADAAG|"
    r"CBC|CFC|CCR|CALGreen|UFAS|BHMA|DHI|SDI|AWI|AAMA|FGIA|NFRC|CRRC|"
    r"SMACNA|NRCA|TIA|EIA|IEEE|NEMA|NEC|ASCE|AISC|AISI|AWCI|CISCA|GA|"
    r"TCNA|MIA|SSPC|MPI|WDMA|NAAMM|ASME|ASSE|IAPMO|UPC|UMC|ICC|CSI|"
    r"Publication\s+A58\.1|"
    r"Standard\s+AA-[A-Z0-9]+|AA-[A-Z0-9]+|FS\s+[A-Z0-9.-]+|"
    # Architectural hardware finishes and codes
    r"US[0-9]{1,2}[A-Z]?|6[0-9]{2}|BHMA\s+[0-9]{3,4}|ANSI/BHMA\s+[A-Z0-9.-]+|SR[0-9]{2}|"
    # Environmental & material certification standards
    r"LEED|CASRN|EPD|Greenguard(?:\s+Gold)?|SCS\s+Indoor\s+Advantage(?:\s+Gold)?|"
    r"Regional\s+Materials|Vapor\s+Retarder|Thermal\s+Insulation|"
    r"Low[- ]Emitting(?:\s+Materials?)?|PS[- ]Type\s+III|"
    r"Product\s+Specific\s+Type\s+III(?:\s+\(PS[- ]Type\s+III\))?|"
    # Generic specification section titles and CSI divisions
    r"Closeout\s+Procedures|Cast[- ]in[- ]Place\s+Concrete|"
    r"Concrete\s+(?:Reinforcing|Finishing|Unit\s+Masonry)|"
    r"Structural\s+Steel\s+Framing|Steel\s+Decking|Cold[- ]Formed\s+Metal\s+Framing|"
    r"Metal\s+(?:Fabrications?|Stairs|Roofing)|Formed\s+Metal|"
    r"Coiled\s+Wire\s+Mesh\s+Screens?|Rough\s+Carpentry|"
    r"Architectural\s+Wood\s+Casework|Solid\s+Surfacing\s+Fabrications?|"
    r"Sheet\s+Waterproofing|Pre[- ]Applied\s+Sheet\s+Waterproofing|"
    r"Thermoplastic\s+Sheet\s+Waterproofing|Crystalline\s+Waterproofing|"
    r"Below\s+Grade\s+Vapor\s+Retarders?|Metal\s+Wall\s+Rainscreen\s+System|"
    r"Polyvinyl\s+Chloride|Firestopping|Joint\s+Sealants?|"
    r"Overhead\s+Coiling\s+Doors?|Aluminum[- ]Framed\s+Storefronts?|Louvers?|"
    r"Non[- ]Structural\s+Metal\s+Framing|Portland\s+Cement\s+Plastering|"
    r"Gypsum\s+Board|Tiling|Tile\s+Carpeting|Fire[- ]Suppression\s+Standpipes?|"
    r"Wet[- ]Pipe\s+Sprinkler\s+Systems?|Sanitary\s+Waste\s+Interceptors?|"
    r"Refrigerant\s+Piping|Centrifugal\s+HVAC\s+Fans?|"
    r"Split[- ]System\s+Air[- ]Conditioners?|Variable\s+Refrigerant\s+Flow|"
    r"Exterior\s+Lighting|Medium[- ]Voltage\s+Transformers?|"
    r"Switchboards?|Panelboards?|Electricity\s+Metering|Conduits?|"
    r"Pullboxes|Backboxes|Tactile\s+Warning\s+Surfacing|"
    r"Stormwater\s+Gravity\s+Piping|Geotechnical\s+Investigation|"
    # Civil, earthwork, and deep foundation terms
    r"Auger\s+Pressure[- ]Grouted\s+Displacement\s+Piles?|Pressure[- ]Grouted|"
    r"Drilled\s+Concrete\s+Piers?|Driven\s+Piles?|Rammed\s+Aggregate\s+Piers?|Aggregate\s+Piers?|"
    r"Excavation\s+Support\s+and\s+Protection|Trenching\s+and\s+Backfilling|Rock\s+Removal|"
    r"Site\s+Clearing|Asphalt\s+Paving|Concrete\s+Paving|Parking\s+Wheel\s+Stops|"
    r"Pavement\s+Markings|Chain\s+Link\s+Fences\s+and\s+Gates|Site\s+Furnishings|"
    r"Water\s+Utilities|Sanitary\s+Sewer|Roughing[- ]in|Delegated[- ]Design(?:\s+Submittals?)?|"
    # Generic submittal types and execution requirements
    r"Submittal\s+Procedures|Graphic\s+Submittals|INFORMATIONAL\s+SUBMITTALS|"
    r"Pre[- ]construction|GUARANTIES|Warranties|AS[- ]BUILTS|WARRANTIES\s+AND\s+BONDS|"
    r"Additional\s+Guaranties|Submittal\s+Meeting|Architect\'s\s+Digital\s+Data\s+Files|"
    r"Resubmittals|Certifications\s+Submittals|CALGreen\s+Submittals|For\s+CALGreen|"
    r"Manufacturer\'s\s+Installation\s+Instructions|Waterproofing\s+Warranty|"
    r"MAINTENANCE\s+DATA\s+SUBMITTALS|Applicator\s+Qualifications|Brush[- ]Outs|"
    r"Shop[- ]fabricate|Fabricat(?:e|ed|ion|ing)?|Hot[- ]Dip(?:\s+Process)?|"
    r"Web[- ]Based\s+Project\s+Software|Architect\'s\s+Selection|Bentonite\s+Granules?|"
    r"Revit|ER[- ]\d{3,5}|Web[- ]site|NAIMA|SSMA|Design\s+Coiled|"
    # Generic materials, grouts, sealants, and components
    r"Grout|Grouting|Non[- ]Shrink\s+(?:Non[- ]Metallic\s+)?Grout|High\s+Flow\s+Grout|"
    r"Nonshrink\s+Metallic\s+Grout|Hydrophilic\s+Grout|Hydrophilic\s+Sealant|"
    r"Slab\s+Crack\s+Repair\s+Sealant|Crack\s+Repair\s+Sealant|Grout\s+Color|"
    r"Powder[- ]Actuated\s+Floor\s+Track\s+Fastenings?|Type\s+BF[- ]411D|Type\s+SS18[- ]8|"
    r"Cadmium[- ]plated|Automated\s+Hot[- ]Air\s+Welders?|Membrane\s+Lap\s+Sealant|"
    r"Preservative[- ]treated\s+Douglas|Solid[- ]Surfacing[- ]Material\s+Thickness|"
    r"UNDER[- ]SLAB\s+PRE[- ]APPLIED\s+SHEET\s+MEMBRANE|VERTICAL\s+PRE[- ]APPLIED\s+SHEET\s+MEMBRANE|"
    r"VOC[- ]compliant|Waterproofing\s+Membrane|Grout[- ]Filled\s+Splice\s+Sleeves?|"
    r"High\s+Range\s+Water\s+Reducers?|Electronic\s+Conductance\s+Leak\s+Detection|"
    r"RC1\s+Resilient\s+Channel|Door\s+Louvers?|Sound\s+Deadeners?|Cast\s+Lexan\s+Sheet|"
    r"WP[- ]3\s+Type\s+Below[- ]Grade\s+Self[- ]Adhering\s+Sheet\s+Waterproofing|"
    r"Ground\s+Granulated\s+Blast[- ]Furnace\s+Slag|INTERCOM\s+SYSTEM|"
    r"North\s+American\s+Insulation\s+Manufacturer\'s\s+Association|"
    # Generic door, hardware, and storefront terms
    r"Locksets?|Latchsets?|Silencers?|Coordinators?|Turnstiles?|"
    r"Exit\s+Devices?|Door\s+Closers?|Wall\s+Bumpers?|Floor\s+Stops?|Door\s+Stops?|"
    r"Hinges?|Pivots?|Thresholds?|Weatherstripping|Gaskets?|Glazing\s+Gaskets?|"
    r"Push[- ]Pulls?|Curtain\s+Jamb\s+Guides?|Horizontal\s+Mullion\s+Deflectors?|"
    r"Mullions?|Fenestration|Storefronts?|Torsion\s+Rods?|Spring\s+Counterbalance|"
    r"Sound\s+Deadeners?|Bitumastic|Contractor\'s\s+Hardware\s+List|"
    r"Construction\s+Keying|Keying|Mortised?|Phillips[- ]head|Non[- ]corrosive|"
    r"Hot[- ]formed|Weatherproof|Shore\s+A\s+Durometer|Durometer|Crazing|"
    r"Discoloration|Design\s+Windloads?|Cantilever\s+Members?|"
    r"Handrails?|Guardrails?|Stair\s+Nosings?|Elevator\s+Sump\s+Pit\s+Grating|"
    r"Cable\s+Rails?|D1\.2|"
    r"(?:Water[- ]Resistant\s+)?Gypsum\s+(?:Backing\s+Board|Liner\s+Panels?|Wallboard|Sheathing|Coreboard|Panel\s+Products?)|"
    r"Receive\s+Screw[- ]Attached\s+Gypsum\s+Panel\s+Products?|"
    r"(?:Metal\s+)?(?:Fascia|Soffit)(?:\s+and\s+Soffit)?\s+Panels?|METAL\s+FASCIA\s+AND\s+SOFFIT\s+PANELS|"
    r"Self[- ]adhering\s+(?:Sheet\s+)?Membrane|Through[- ]wall\s+Flashing(?:\s+Membrane)?|Weather[- ]Resistive\s+Barrier|WEATHER[- ]RESISTIVE\s+BARRIER|"
    r"Foamed[- ]in[- ]Place\s+Insulation|Fluorocarbon\s+Coating|Fluoropolymer\s+(?:Two|Three|Four)[- ]Coat\s+System|"
    r"(?:Pair|Single)\s+(?:HM|Hollow\s+Metal)?\s*(?:Non[- ]Rated|Fire[- ]Rated)?\s*(?:Storeroom|Toilet|Office|Exit)?\s*Doors?|Cypher[- ]Lock|"
    r"Fastenings?|V[- ]grooved?|Non[- ]hardening"
    r")\b",
    re.I,
)
GENERIC_HEADS = {
    "board", "backer", "panel", "panels", "sealant", "gasket", "isolator",
    "mat", "tile", "membrane", "coating", "system", "sheet", "glass",
    "piles", "pile", "piers", "pier", "submittal", "submittals", "grout", "grouting",
    "fastening", "fastenings", "sleeve", "sleeves", "louver", "louvers", "deadener", "deadeners",
}
GENERIC_SPECIFICATION_TITLE_TYPES = {
    "named_supplier", "masterformat_structure", "materials_products",
    "execution_requirements", "generic_submittals", "code_standards",
    "definitions_abbreviations", "role_references", "generic_manufacturers",
    "astm_ansi_references",
}
_NAME_TOKEN = re.compile(r"(?<![\w.-])[A-Z][A-Za-z0-9&'.-]*")
_HEADING_LINE = re.compile(
    r"^\s*(?:PART\s+[123]\b|"
    r"DIVISION\s+\d{1,2}\b|"
    r"SECTION\s+(?:\d{2}\s*\d{2}\s*\d{2}|\d{5,6})\b|"
    r"[0-4]\d(?:\s*\d{2}){2}\b|"
    r"[0-4]\d{5}\b|"
    r"\d{2}\s*\d{2}\s*\d{2}\b|"
    r"\d+(?:\.\d+)*\s+[A-Z][A-Za-z0-9 /&,().-]{2,})",
    re.I,
)
_GENERIC_LINE_STARTS = {
    "a", "an", "the", "provide", "install", "furnish", "where", "when",
    "this", "these", "each", "all", "manufacturer", "contractor", "owner",
    "fabricate", "erect", "apply", "submit", "deliver", "store", "clean",
    "protect", "prepare", "coordinate", "maintain", "verify", "test",
    "inspect", "locate", "attach", "secure", "fasten", "seal", "finish",
    "connect", "support", "align", "adjust", "repair", "replace", "comply",
    "design", "construct", "perform", "remove", "dispose", "field", "general",
    "workmanship", "execution", "related", "scope", "description",
}
_GENERIC_CONSTRUCTION_PHRASE = re.compile(
    r"(?:(?:formed|extruded|cast|fabricated)\s+(?:metal|steel|aluminum)\s+"
    r"(?:fabrications?|components?|panels?)|lead[- ]in\s+(?:cables?|wires?))\s*[:.;]?",
    re.I,
)
US_STATE_CODES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI",
    "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI",
    "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC",
    "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
    "VT", "VA", "WA", "WV", "WI", "WY", "DC",
}

DEFAULT_EVIDENCE_WEIGHTS = {
    "lexicon": 0.9,
    "legal_suffix": 0.6,
    "tm_symbol": 0.5,
    "mfr_list": 0.5,
    "bod_context": 0.5,
    "domain_match": 0.7,
    "rare_token": 0.25,
    "camel_or_hyphen": 0.25,
    "product_head": 0.2,
    "ner_org": 0.2,
    "location_cue": 0.4,
    "client_standards_context": 0.6,
}


def is_generic_supplier_candidate(value: str) -> bool:
    if is_generic_role_label(value):
        return True
    if (re.search(r"\b(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LP|LLP)\b", value, re.I)
            or "\u00ae" in value or "\u2122" in value or re.search(r"[a-z][A-Z]", value)):
        return False
    return bool(TECHNICAL_TERM_PATTERN.search(value)
                or _GENERIC_CONSTRUCTION_PHRASE.fullmatch(value.strip()))


def score_evidence(evidence: dict, weights: dict | None = None) -> float:
    """Combine independent candidate clues with a noisy-OR score."""
    if evidence.get("allowlist"):
        return 0.0
    weights = weights or DEFAULT_EVIDENCE_WEIGHTS
    remaining = 1.0
    for key, weight in weights.items():
        if evidence.get(key):
            remaining *= 1.0 - float(weight)
    return 1.0 - remaining


def candidate_route(
    score: float, auto_threshold: float = 0.85, drop_threshold: float = 0.25
) -> str:
    if score >= auto_threshold:
        return "auto"
    if score <= drop_threshold:
        return "drop"
    return "verify"


def unexplained_candidates(
    text: str,
    known_terms: Sequence[str] = (),
    weights: Optional[Dict] = None,
) -> List[dict]:
    """Find unusual title/caps runs that may be unlisted product or company names."""
    known = {" ".join(term.split()).casefold() for term in known_terms}
    candidates = []
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if not body.strip() or _HEADING_LINE.match(body):
            offset += len(line)
            continue
        tokens = list(_NAME_TOKEN.finditer(body))
        groups = []
        current = []
        for token in tokens:
            if current and body[current[-1].end():token.start()].strip():
                groups.append(current)
                current = []
            current.append(token)
        if current:
            groups.append(current)

        for group in groups:
            if len(group) > 6:
                continue
            start, end = group[0].start(), group[-1].end()
            value = body[start:end].strip(" ,;:")
            normalized = " ".join(value.split()).casefold()
            parts = value.split()
            if not value or normalized in known or is_generic_supplier_candidate(value):
                continue
            if parts[0].casefold().rstrip(".,") in _GENERIC_LINE_STARTS:
                continue
            rare_token = bool(
                zipf_frequency
                and any(zipf_frequency(part.casefold(), "en") < 3.0 for part in parts)
            )
            camel_or_hyphen = any(
                re.search(r"[a-z][A-Z]|-", part) for part in parts
            )
            product_head = parts[-1].casefold().strip(".,") in GENERIC_HEADS
            evidence = {
                "rare_token": rare_token,
                "camel_or_hyphen": camel_or_hyphen,
                "product_head": product_head,
            }
            if not any(evidence.values()):
                continue
            candidates.append({
                "text": value,
                "start": offset + start,
                "end": offset + end,
                "evidence": evidence,
                "score": score_evidence(evidence, weights),
            })
        offset += len(line)
    return candidates


def candidate_matches(text: str) -> List[Match[str]]:
    """Return unique legal-name, trademark, and known manufacturer candidates in source order."""
    matches = ORGANIZATION_PATTERN.finditer(text)
    combined = list(matches) + list(TRADEMARK_PATTERN.finditer(text)) + list(KNOWN_MANUFACTURER_PATTERN.finditer(text))
    unique = {
        (match.start(), match.end()): match
        for match in combined
        if not is_generic_role_label(match.group(0)) and not is_generic_supplier_candidate(match.group(0))
    }
    return sorted(unique.values(), key=lambda match: (match.start(), match.end()))


def candidate_evidence(
    text: str,
    start: int,
    end: int,
    *,
    lexicon_match: bool = False,
    ner_org: bool = False,
) -> dict:
    """Gather local signals without deciding that a candidate is sensitive."""
    value = text[start:end].strip()
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end]
    context = text[max(0, start - 100):min(len(text), end + 100)]
    parts = value.split()
    email_domains = re.findall(r"@[A-Za-z0-9.-]+", context)
    domain_match = False
    candidate_initials = "".join(
        word[0] for word in re.findall(r"[A-Za-z0-9]+", value)
        if word.casefold() not in {"inc", "llc", "corp", "corporation", "company", "co"}
    ).casefold()
    for domain in email_domains:
        domain_name = domain[1:].split(".", 1)[0].casefold()
        if domain_name and (
            domain_name in normalize_for_matching(value)
            or domain_name == candidate_initials
        ):
            domain_match = True

    is_known_mfr = bool(KNOWN_MANUFACTURER_PATTERN.search(value))
    has_legal_suffix = bool(re.search(
        r"\b(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LP|LLP|Incorporated)\b",
        value,
        re.I,
    ))

    return {
        "lexicon": lexicon_match,
        "legal_suffix": has_legal_suffix or is_known_mfr,
        "tm_symbol": "®" in value or "™" in value,
        "mfr_list": is_known_mfr or bool(re.search(
            r"\b(?:manufacturer|manufacturers|products?)\s*:|"
            r"provide\s+one\s+of\s+the\s+following",
            line,
            re.I,
        )),
        "bod_context": bool(re.search(
            r"\b(?:basis\s+of\s+design|\bBOD\b)", context, re.I
        )),
        "domain_match": domain_match,
        "rare_token": bool(
            zipf_frequency
            and any(zipf_frequency(part.casefold(), "en") < 3.0 for part in parts)
        ),
        "camel_or_hyphen": any(
            re.search(r"[a-z][A-Z]|-", part) for part in parts
        ),
        "product_head": bool(
            parts and parts[-1].casefold().strip(".,") in GENERIC_HEADS
        ),
        "ner_org": ner_org,
        "allowlist": is_generic_supplier_candidate(value),
        "client_standards_context": bool(re.search(
            r"\b(?:owner|client|university|college|hospital|district|department)"
            r"(?:'s)?\s+(?:design\s+)?(?:standards|requirements|guidelines|template)\b",
            context,
            re.I,
        )),
    }


def normalize_for_matching(value: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", value.casefold()))


@lru_cache(maxsize=8192)
def is_common_technical_word(value: str) -> bool:
    word = value.casefold().strip(".,:;()[]")
    if not zipf_frequency or not re.fullmatch(r"[a-z]{4,24}", word):
        return False
    nouns = {word, word[:-1]} if word.endswith("s") else {word}
    stems = {noun[:-3] for noun in nouns if len(noun) >= 8 and noun.endswith("tal")}
    stems.update(noun[:-2] for noun in nouns if len(noun) >= 6 and noun.endswith("up"))
    stems.update(noun for noun in nouns if len(word) >= 8 and word.endswith("ates"))
    if any(zipf_frequency(stem, "en") >= 3.3 for stem in stems):
        return True
    forms = {word}
    forms.update(word[:index] + word[index + 1] + word[index] + word[index + 2:]
                 for index in range(len(word) - 1))
    if word.endswith("ing") and len(word) > 6:
        stem = word[:-3]
        if zipf_frequency(stem, "en") >= 3.3:
            return True
    if re.search(r"icals?$", word) and zipf_frequency(word, "en") >= 2.5:
        return True
    if re.fullmatch(r"reports?|submittals?|certificates?|drawings?|schedules?", word):
        return zipf_frequency(word, "en") >= 3.3
    for position in range(3, len(word) - 3):
        prefix, head = word[:position], word[position:]
        if head in {"work", "cover", "fill"} and min(
            zipf_frequency(prefix, "en"), zipf_frequency(head, "en")
        ) >= 3.3:
            return True
    return any(
        re.search(r"(?:ings?|tions?|ments?|ities|icals?|ators?|ances?|als?)$", form)
        and zipf_frequency(form, "en") >= 3.3
        for form in forms
    )


@lru_cache(maxsize=8192)
def is_common_identity_candidate(value: str) -> bool:
    location = re.fullmatch(r"([^,\d]+),\s*([A-Za-z ]+?)(?:\s+\d{5}(?:-\d{4})?)?", value.strip())
    if location and " ".join(location.group(1).casefold().split()) in us_city_names() and (
        location.group(2).strip().casefold() in {state.casefold() for state in us_state_names()}
    ):
        return False
    words = value.split()
    return bool(words) and len(words) <= 4 and all(
        is_common_technical_word(word) or (
            zipf_frequency and re.fullmatch(r"[A-Za-z]{3,24}", word.strip(".,:;()[]"))
            and zipf_frequency(word.casefold().strip(".,:;()[]"), "en") >= 3.3
        )
        for word in words
    )


def generic_specification_title_locations(document):
    lines = {}
    for span in document.spans:
        if not span.is_ocr and not span.image_kind and span.zone not in {"header", "footer", "margin"}:
            lines.setdefault((span.page_number, span.block_number, span.line_number), []).append(span)
    lines = {key: sorted(spans, key=lambda span: span.word_number) for key, spans in lines.items()}
    index_heading = re.compile(r"(?:TABLE\s+OF\s+CONTENTS|SPECIFICATIONS?\s+INDEX)(?:\s+\(?CONTINUED\)?)?\s*:?", re.I)
    index_pages = {key[0] for key, spans in lines.items()
                   if index_heading.fullmatch(" ".join(span.text for span in spans).strip())}
    index_pages.update(
        span.page_number for span in document.spans
        if re.search(r"\b(?:TABLE\s+OF\s+CONTENTS|SPECIFICATIONS?\s+INDEX|000110)\b", span.text, re.I)
    )
    protected = set()
    connectors = {"and", "or", "of", "the", "for", "by", "to", "in", "with"}
    for key, spans in lines.items():
        if key[0] not in index_pages:
            continue
        code_words = 1 if re.fullmatch(r"[0-4]\d{5}", spans[0].text) else 3
        if len(spans) < code_words or not re.fullmatch(
            r"[0-4]\d(?:\s*\d{2}){2}", " ".join(span.text for span in spans[:code_words]),
        ):
            continue
        title = spans[code_words:]
        if not title:
            title = lines.get((key[0], key[1], key[2] + 1), [])
            if not title or abs(title[0].bbox[1] - spans[0].bbox[1]) > 2 or title[0].bbox[0] < spans[-1].bbox[2]:
                continue
        value = " ".join(span.text for span in title)
        if candidate_matches(value) or re.search(r"[a-z][A-Z]|[\d@]|https?://|www\.", value):
            continue
        cleaned_value = re.sub(r"\s*\((?:SE|Civil|Arch|MEP|Structural|Landscape|[A-Z]{1,4})\)\s*$", "", value, flags=re.I).strip()
        words = [word.casefold().strip(".,:;[]") for word in re.split(r"[\s/&()-]+", cleaned_value or value) if word]
        if not words:
            continue
        if is_generic_supplier_candidate(value) or is_generic_supplier_candidate(cleaned_value) or (
            any(is_common_technical_word(word) or word in GENERIC_HEADS for word in words)
            and all(word in connectors or is_common_technical_word(word) or (
                zipf_frequency and re.fullmatch(r"[a-z]{3,24}", word) and zipf_frequency(word, "en") >= 3.3
            ) for word in words)
        ):
            protected.update((span.page_number, span.start_char, span.end_char) for span in title)

    section_heading = re.compile(
        r"^[ \t]*(?:SECTION[ \t]+(?:\d{2}[ \t]*){3}\b|SECTION[ \t]+[0-4]\d{5}\b|"
        r"DIVISION[ \t]+(?:0\d|[1-4]\d)\b|[0-4]\d{5}[ \t]+[A-Z])",
        re.I,
    )
    for key, spans in lines.items():
        if key[0] in index_pages:
            continue
        line_text = " ".join(span.text for span in spans)
        match = section_heading.match(line_text)
        if not match:
            continue
        code_words = 1 if re.fullmatch(r"[0-4]\d{5}", spans[0].text) else (2 if spans[0].text.upper() in {"SECTION", "DIVISION"} and (len(spans) > 1 and re.fullmatch(r"[0-4]\d{5}|\d{1,2}", spans[1].text)) else 4)
        title = spans[code_words:]
        if not title:
            continue
        value = " ".join(span.text for span in title).strip(" -:–—")
        if not value or candidate_matches(value) or re.search(r"[a-z][A-Z]|[\d@]|https?://|www\.", value):
            continue
        if is_generic_supplier_candidate(value):
            protected.update((span.page_number, span.start_char, span.end_char) for span in title)
    return protected


def generic_technical_locations(document, findings):
    candidates = set()
    identity_locations = set()
    candidate_lines = set()
    candidate_groups = {}
    title_locations = generic_specification_title_locations(document)
    for finding in findings:
        if (
            finding.evidence.get("lexicon_source") == "human"
            or finding.entity_type not in GENERIC_SPECIFICATION_TITLE_TYPES
            or finding.llm_action == "flag" or finding.learned_action == "flag"
        ):
            title_locations.difference_update(
                (span.page_number, span.start_char, span.end_char) for span in finding.spans
            )
    connectors = {"and", "or", "of", "the", "for", "by", "to", "in"}
    for finding in findings:
        locations = {(span.page_number, span.start_char, span.end_char) for span in finding.spans}
        if finding.evidence.get("lexicon_source") == "human":
            identity_locations.update(locations)
            continue
        candidates.update(locations)
        candidate_lines.update((span.page_number, span.block_number, span.line_number) for span in finding.spans)
        groups = {}
        for span in finding.spans:
            key = (span.page_number, span.block_number, span.line_number)
            groups.setdefault(key, set()).add((span.page_number, span.start_char, span.end_char))
        for key, group in groups.items():
            candidate_groups.setdefault(key, []).append(group)
        if finding.llm_action == "keep" or finding.learned_action == "keep":
            continue
        for occurrence in finding.occurrences or [finding.spans]:
            if len(occurrence) > 1 and any(
                span.text.casefold().strip(".,:;()[]") not in connectors
                and not is_common_technical_word(span.text)
                for span in occurrence
            ):
                identity_locations.update(
                    (span.page_number, span.start_char, span.end_char) for span in occurrence
                )
    candidates.difference_update(identity_locations)
    if not candidates:
        return title_locations
    lines = {}
    blocks = {}
    candidate_blocks = {(page, block) for page, block, _ in candidate_lines}
    for span in document.spans:
        key = (span.page_number, span.block_number, span.line_number)
        if key in candidate_lines:
            lines.setdefault(key, []).append(span)
        if key[:2] in candidate_blocks:
            blocks.setdefault(key[:2], []).append(span)
    identity_cues = re.compile(
        r"\b(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LLP|LP)\b|"
        r"[\w.+-]+@[\w.-]+|(?:https?://|www\.)|[\u00ae\u2122]|"
        r"\b(?:owner|client|supplier|manufacturer|vendor|architect|engineer|consultant|"
        r"contractor|reviewer|registrant|manager|coordinator|prepared\s+by|"
        r"project(?:\s+(?:name|title|location))?|building(?:\s+name)?|location|name)\s*:",
        re.I,
    )
    context = re.compile(
        r"\b(?:Division\s+\d{1,2}|Section\s+\d{1,6}(?:[.-][A-Z0-9]+)*|"
        r"(?:Section\s+)?(?:\d{2}\s+){2}\d{2}|"
        r"PART\s+[123]|requirements?|equipment|systems?|coordination|coordinator|"
        r"installation|submittals?|execution|shall|coordinate|designated|"
        r"maintenance|materials?|moisture|compaction|percent|utilities|piping|conduits?)\b", re.I,
    )
    protected = set()
    for key, spans in lines.items():
        ordered = sorted(spans, key=lambda span: span.word_number)
        label = []
        for span in ordered:
            label.append(span)
            if ":" in span.text:
                break
        if label and re.search(r"\b(?:Report|Submittal|Certificate|Drawing|Schedule)s?:$", label[-1].text, re.I) and all(
            is_common_technical_word(span.text) for span in label
        ):
            protected.update(
                (span.page_number, span.start_char, span.end_char)
                for span in label if not span.is_ocr and not span.image_kind
                and span.zone not in {"header", "footer", "margin"}
                and (span.page_number, span.start_char, span.end_char) in candidates
            )
        block = blocks[key[:2]]
        text = " ".join(span.text for span in sorted(
            block, key=lambda span: (span.line_number, span.word_number)
        ))
        if not context.search(text) or identity_cues.search(text):
            continue
        supported = set()
        for group in candidate_groups[key]:
            outside = " ".join(span.text for span in block
                               if (span.page_number, span.start_char, span.end_char) not in group)
            if context.search(outside):
                supported.update(group)
        for span in spans:
            location = (span.page_number, span.start_char, span.end_char)
            footnote = re.fullmatch(r"([A-Za-z]{4,24})\d{1,2}", span.text.strip(".,:;()[]"))
            footnote_label = bool(
                footnote and span.has_superscript_suffix and zipf_frequency
                and zipf_frequency(footnote.group(1).casefold(), "en") >= 3.3
                and span.page_number <= len(document.page_heights)
                and document.page_heights[span.page_number - 1] * 0.1 <= span.bbox[1]
                and span.bbox[3] <= document.page_heights[span.page_number - 1] * 0.9
            )
            if span.is_ocr or span.image_kind or span.zone in {"header", "footer"}:
                continue
            if span.zone == "margin" and not footnote_label:
                continue
            if location in candidates and location in supported and (
                is_common_technical_word(span.text) or footnote_label
            ):
                protected.add(location)
    return protected | title_locations


@lru_cache(maxsize=1)
def us_city_names() -> set[str]:
    """Load a local US city gazetteer when geonamescache is installed."""
    try:
        from geonamescache import GeonamesCache
    except ImportError:
        return set()
    return {
        " ".join(city["name"].casefold().split())
        for city in GeonamesCache().get_cities().values()
        if city.get("countrycode") == "US" and city.get("name")
    }


@lru_cache(maxsize=1)
def us_state_names() -> set[str]:
    try:
        from geonamescache import GeonamesCache
    except ImportError:
        return US_STATE_CODES
    return US_STATE_CODES | {
        state["name"] for state in GeonamesCache().get_us_states().values()
    }


def site_location_candidates(
    text: str,
    location_cues: Sequence[str] = (),
    known_terms: Sequence[str] = (),
    weights: Optional[Dict] = None,
) -> List[dict]:
    """Find gazetteer place names only when the surrounding line signals location."""
    states = "|".join(re.escape(state) for state in sorted(us_state_names(), key=len, reverse=True))
    postal_pattern = re.compile(
        r"(?im)^[ \t]*(?P<value>\d{1,6}[ \t]+"
        r"(?:[A-Z0-9][A-Z0-9.'-]*[ \t]+){1,6}"
        r"(?:Street|St|Road|Rd|Avenue|Ave|Boulevard|Blvd|Drive|Dr|"
        r"Lane|Ln|Way|Court|Ct|Parkway|Pkwy|Place|Pl)\.?"
        r"[ \t,]*(?:(?:\r?\n[ \t]*)?"
        r"(?:Suite|Ste|Unit|Floor|Fl)\.?[ \t]+[#A-Z0-9][A-Z0-9-]*[ \t,]*)?"
        r"(?:\r?\n[ \t]*)?"
        r"[A-Z][A-Z.'-]*(?:[ \t]+[A-Z][A-Z.'-]*){0,3},[ \t]*"
        rf"(?:{states})[ \t]+\d{{5}}(?:-\d{{4}})?)(?!\w)"
    )
    results = [
        {
            "text": match.group("value"),
            "start": match.start("value"),
            "end": match.end("value"),
            "evidence": {"location_cue": True, "postal_address": True},
            "score": 0.99,
            "entity_type": "site_address",
        }
        for match in postal_pattern.finditer(text)
    ]
    cities = us_city_names()
    if not cities:
        return results
    cues = tuple(location_cues) or (
        "located in", "project site", "site location", "city of", "county of",
        "project address",
    )
    cue_pattern = re.compile(
        r"(?:" + "|".join(re.escape(cue) for cue in cues) +
        r"|\bsite\s+in\b|\bproject\s+in\b)",
        re.I,
    )
    known = {" ".join(term.split()).casefold() for term in known_terms}
    stoplist = {"reading", "mobile"}
    address_ranges = [(item["start"], item["end"]) for item in results]
    for line_match in re.finditer(r"[^\r\n]+", text):
        line = line_match.group()
        if not cue_pattern.search(line):
            continue
        state_zip = re.search(
            r"\b([A-Z]{2})\s+(\d{5}(?:-\d{4})?)\b", line
        )
        if not state_zip or state_zip.group(1) not in US_STATE_CODES:
            continue
        label = re.search(
            r"\b(?:project\s+address|site\s+address|project\s+site|"
            r"site\s+location)\s*[:\-]?\s*(?P<value>.+)$",
            line,
            re.I,
        )
        if not label:
            continue
        value = label.group("value").strip()
        start = line_match.start() + label.start("value")
        end = line_match.start() + label.end("value")
        evidence = {"location_cue": True}
        results.append({
            "text": value,
            "start": start,
            "end": end,
            "evidence": evidence,
            "score": score_evidence(evidence, weights),
            "entity_type": "site_address",
        })
        address_ranges.append((start, end))

    place_pattern = re.compile(
        r"(?<![A-Za-z])(?:[A-Z][A-Za-z.'-]*"
        r"(?:[ \t]+[A-Z][A-Za-z.'-]*){0,2})(?![A-Za-z])"
    )
    for match in place_pattern.finditer(text):
        if any(start <= match.start() and match.end() <= end for start, end in address_ranges):
            continue
        value = " ".join(match.group().split()).casefold()
        if value in stoplist or value not in cities or value in known:
            continue
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end < 0:
            line_end = len(text)
        line = text[line_start:line_end]
        state = re.match(
            rf",[ \t]*(?:{states})\b(?:[ \t]+\d{{5}}(?:-\d{{4}})?)?",
            text[match.end():line_end],
            re.I,
        )
        if state:
            end = match.end() + state.end()
            results.append({
                "text": text[match.start():end],
                "start": match.start(), "end": end,
                "evidence": {"location_cue": True, "city_state": True},
                "score": 0.99, "entity_type": "site_address",
            })
            address_ranges.append((match.start(), end))
            continue
        state_zip = bool(re.search(r",\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", line))
        if not cue_pattern.search(line) and not state_zip:
            continue
        evidence = candidate_evidence(text, match.start(), match.end())
        evidence["location_cue"] = True
        results.append({
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
            "evidence": evidence,
            "score": score_evidence(evidence, weights),
            "entity_type": "site_specifics_technical",
        })
    return results


def preserve_line_boundaries(text: str, spans: Sequence[Span]) -> str:
    """Mark source line changes without shifting the character offsets."""
    characters = list(text)
    previous = None
    for span in sorted(spans, key=lambda item: item.start_char):
        if previous is not None and (
            span.page_number,
            span.block_number,
            span.line_number,
        ) != (
            previous.page_number,
            previous.block_number,
            previous.line_number,
        ):
            for index in range(previous.end_char, span.start_char):
                if characters[index].isspace():
                    characters[index] = "\n"
        previous = span
    return "".join(characters)


def looks_like_proper_name(text: str) -> bool:
    """Conservatively recognize profiled or model-retained proper-name candidates."""
    value = " ".join(text.split())
    if not value or is_generic_supplier_candidate(value):
        return False
    if "®" in value or "™" in value:
        return True
    return bool(re.search(r"[a-z][A-Z]", value) or re.search(
        r"\b(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.|Ltd\.?|LP|LLP)\b",
        value,
        re.I,
    ))
