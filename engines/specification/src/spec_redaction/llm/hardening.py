"""Resilience helpers for the LLM detection stage (stdlib only).

Each helper maps to a failure seen in a real llama3.2 run on a 21-page spec:

  * 56% of wall time went to timeouts, and 3 failed pages discarded 18 good ones
        -> DiskCache + extract_resilient (split a failing chunk instead of
           resending the same input, and keep finished work on disk)
  * 46 "Unknown entity type" drops (astm_ansi_reference, code_standard, ...)
        -> normalize_entity_type, askable_types (never ask for KEEP types)
  * 6 items that were bare strings ("entity_type", "confidence", ...)
        -> validate_entities
  * 'Jane Doe', 'Galveston', 'Project number' echoed from policy.yaml examples
        -> sanitize_description, label-echo rejection
"""
import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple
from ..models.enums import EntityType

PROMPT_VERSION = "v8-part-number-keep"

LEGACY_ENTITY_CLASSIFICATION_RULES = (
    "CLASSIFICATION RULES:\n"
    "- Choose an allowed entity_type from source evidence, independently of sensitivity and action. "
    "ORG, PERSON, PROJ, CONTRACT, PRODUCT, and ENTITY are pseudonym prefixes, not entity_type values. "
    "A proposed type, old mapping, profile ID, capitalization, or earlier model decision is not evidence of its class.\n"
    "- Organizations: use owner_client_name for the named owner/client organization; "
    "architect_firm_name, engineer_firm_name, consultant_firm_name, cm_gc_firm_name, or "
    "commissioning_agent_name only when the source establishes that firm's role. "
    "Use named_supplier for an actual manufacturer, vendor, supplier, or company brand, "
    "and named_subcontractor for a named trade subcontractor. A company in a basis-of-design "
    "list is still a company, not a product or project. Do not invent an organizational role.\n"
    "- People: use project_manager_name, architect_of_record_name, spec_writer_name, "
    "reviewer_name, or registrant_name when the source establishes that individual's role. "
    "Use role_name_combos for an actual person's name with a role, never for a firm or a bare role label.\n"
    "- Projects: project_name is the actual project/design-program title, project_number is "
    "a source-labeled project identifier, and building_name is a named building/campus. "
    "Do not classify the architect, owner, street address, or a branded product as the project.\n"
    "- Contracts: contract_number is a source-labeled contract, agreement, bid, tender, or RFP identifier. "
    "Distinguish it from project_number by its field label and local context, not digit format. "
    "Copy only the identifier value, not its label. Standards, section numbers, drawing references, "
    "and unlabeled technical part/model numbers are not project or contract identifiers.\n"
    "- Products: use basis_of_design for a specific branded product or product line, not "
    "its manufacturer or the literal Basis-of-Design heading. Use person_product_names only "
    "when source context identifies a named product that resembles a person's name. "
    "Return the manufacturer and its product separately; never share their identity IDs. "
    "Ordinary materials, components, units, and Part # identifiers remain technical KEEP content.\n"
    "- Locations: site_address identifies the project site; mailing_address identifies an office "
    "or contact address. Retain the complete source-backed address in that category, including suites.\n"
    "- Preserve generic roles, specifications, headings, blank-form instructions, and standards "
    "under their configured KEEP categories. If the source cannot distinguish the classes, "
    "candidate review must return uncertain rather than fabricate a specific class or use ENTITY.\n"
)

ENTITY_CLASSIFICATION_RULES = (
    "CLASSIFICATION RULES:\n"
    "- Classify from source text and local context, independently of sensitivity/action. "
    "Capitalization, proposed types, old decisions, and IDs are not class evidence. "
    "ORG/PERSON/PROJ/CONTRACT/PRODUCT/ENTITY are pseudonym prefixes, not entity types.\n"
    "- Organizations: named_supplier means an actual manufacturer/vendor/company brand; "
    "named_subcontractor means a named trade subcontractor. Use owner_client_name or a "
    "specific firm/agent type only when the source states that organization's role. "
    "A manufacturer in a basis-of-design list remains a company.\n"
    "- People: assign the documented individual role (project manager, architect of record, "
    "spec writer, reviewer, registrant); role_name_combos requires a real person's name, "
    "not a firm or bare role.\n"
    "- Projects/contracts: project_name is the project/program title; building_name is a "
    "named building/campus. Project and contract numbers require their field labels; copy "
    "the identifier, not the label. Standards, section/drawing references, models, and "
    "Part # identifiers are technical KEEP, not project/contract numbers.\n"
    "- Products: basis_of_design is a branded product/line, not its manufacturer or a heading. "
    "person_product_names requires an evidenced product resembling a person's name. "
    "Return company and product separately; never share IDs or aliases between them.\n"
    "- Aliases require an explicit source relationship (parenthetical abbreviation/also known as), "
    "not co-occurrence, similar spelling, or a product/company relationship.\n"
    "- Locations: site_address requires evidence of the actual project site; a city/state "
    "or jurisdiction alone is insufficient. Office/contact addresses are mailing_address. "
    "Preserve the complete source-backed address, including suites.\n"
    "- Generic roles, headings, blank forms, materials, standards bodies and codes belong "
    "to policy KEEP types. If the class is unresolved, use uncertain/FLAG, not an invented identity.\n"
    "EXAMPLES: 'Example Manufacturing LLC' = company; 'Example LLC / Panel System' = "
    "company + product. 'Manufacturer's standard finish', 'Installer Qualifications', "
    "'Basis of Design', 'Project Manual' = generic. 'Project: Campus Expansion' = project "
    "title, not a building. 'Part #ZX-3' = technical KEEP; 'Project No: ZX-3' = project "
    "number. 'Jurisdiction: Bay City' is not a site address. 'Architect' = role; "
    "'Project Manager: Avery Quinn' = person. ASTM/ANSI references = standards, not vendors.\n"
)

PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "context": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "facility_type": {"type": "string"},
                "site_or_jurisdiction_clues": {
                    "type": "array", "items": {"type": "string"}
                },
            },
            "required": ["summary", "facility_type", "site_or_jurisdiction_clues"],
            "additionalProperties": False,
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "canonical": {"type": "string"},
                    "entity_type": {"type": "string", "enum": sorted(entity_type.value for entity_type in EntityType)},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "role": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "id", "canonical", "entity_type", "aliases", "role", "evidence"
                ],
                "additionalProperties": False,
            },
        },
        "product_to_company": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product": {"type": "string"},
                    "company": {"type": "string"},
                },
                "required": ["product", "company"],
                "additionalProperties": False,
            },
        },
        "owner_specific_passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["quote", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["context", "entities", "product_to_company", "owner_specific_passages"],
    "additionalProperties": False,
}

# Types the LLM should not be asked about: rules/metadata scrubbing own them.
RULE_OR_META_TYPES = {
    "email_address", "phone_number", "fax_number", "website_url", "permit_number",
    "pdf_metadata", "bookmarks", "comments_annotations", "embedded_file_paths",
    "headers_footers", "watermarks", "revision_issue_blocks",
    "header_footer_project_identifiers", "header_footer_revision_info",
    "header_footer_person_names", "pdf_metadata", "pdf_author", "pdf_company",
    "pdf_manager", "pdf_custom_properties", "pdf_sharepoint_metadata",
    "pdf_xmp_metadata", "pdf_content_type_ids",
}

COMPANY_TYPES = {
    "owner_client_name", "architect_firm_name", "engineer_firm_name",
    "consultant_firm_name", "cm_gc_firm_name", "commissioning_agent_name",
    "named_subcontractor", "named_supplier", "basis_of_design",
}

_GENERIC_PARTY = re.compile(
    r"^(the\s+)?(manufacturer|supplier|vendor|fabricator|installer|contractor|"
    r"subcontractor|architect|engineer|owner|client|testing agency)"
    r"(['’]s)?\b",
    re.I,
)
_GENERIC_ROLE_LABEL = re.compile(
    r"(?:the\s+)?(?:manufacturers?|suppliers?|vendors?|fabricators?|"
    r"installers?|contractors?|subcontractors?|owners?|clients?|tenants?|"
    r"architects?(?:\s+of\s+record)?|engineers?(?:\s+of\s+record)?|"
    r"consultants?|testing\s+agency|construction\s+manager|general\s+contractor|"
    r"commissioning\s+agent|project\s+(?:manager|coordinator)|"
    r"(?:specification|spec)\s+writer|reviewer)"
    r"(?:['\u2019]s|['\u2019])?(?:\s+(?:names?|firm(?:\s+name)?|"
    r"company(?:\s+name)?))?\s*[:.;]?",
    re.I,
)


_GENERIC_SPEC_LABEL = re.compile(
    r"(?:installing\s+company|basis\s*[-\u2010-\u2015]|"
    r"basis(?:\s*[-\u2010-\u2015]\s*|\s+)of"
    r"(?:\s*[-\u2010-\u2015]\s*|\s+)design(?:\s+products?)?|"
    r"(?:installer|manufacturer)(?:['\u2019]s)?\s+"
    r"(?:qualifications|warranty|standard\s+finish)|project\s+manual|"
    r"(?:the\s+)?entity\s+named\s+as\s+such\s+in\s+the\s+agreement|"
    r"rfi\s+(?:number|no\.?)|e[\s\-\u2010-\u2015]?mail(?:\s+address)?|electronic\s+mail|"
    r"(?:list\s+)?subcontractors?(?:\s+and)?|"
    r"(?:subcontractors?\s+and\s+)?major\s+material\s+suppliers?\s+list|"
    r"(?:[o0]\s*)?file)\s*[:.;]?",
    re.I,
)


def is_generic_role_label(text: str) -> bool:
    normalized = " ".join(re.sub(r"[\u200b\ufeff\u2060]", "", text).split())
    return bool(_GENERIC_ROLE_LABEL.fullmatch(normalized) or _GENERIC_SPEC_LABEL.fullmatch(normalized))


def is_generic_party_phrase(text: str) -> bool:
    """Reject role-led phrases unless they contain a proper name."""
    if is_generic_role_label(text):
        return True
    words = text.split()
    return bool(_GENERIC_PARTY.match(text)) and not any(
        word[:1].isupper() for word in words[1:]
    )


def has_site_context(value: str, text: str, identity_names: Iterable[str] = ()) -> bool:
    normalized = " ".join(text.split()).casefold()
    name = " ".join(value.split()).casefold()
    if not name:
        return False
    pattern = rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])"
    for match in re.finditer(pattern, normalized):
        before = normalized[max(0, match.start() - 240):match.start()]
        if re.search(
            r"\b(?:project\s+(?:site|location|address)|site\s+(?:location|address)|"
            r"located\s+(?:at|in))\s*[:=-]?\s*$", before,
        ):
            return True
        if re.search(r"\b(?:jurisdiction|office|mailing|contact|architect|engineer|consultant)\b", before):
            continue
        after = normalized[match.end():match.end() + 160]
        if ("project manual" in before
                and re.search(r"\b(?:project|proj)\s*(?:number|no\.?|#)\s*:\s*[a-z0-9.-]*\d", after)
                and not re.search(r"\b(?:jurisdiction|office|mailing|code|department)\b", after)):
            return True
        if re.search(r"\bproject(?:\s+name)?\s*:\s*(?!manual\b)[^:;]{3,160}$", before):
            return True
        if any(" ".join(identity.split()).casefold() in before for identity in identity_names if identity):
            return True
        if re.search(r"\b(?:building|bldg|garage|campus)\s*[-#]?\s*(?:\d[a-z0-9.-]*|[a-z])\b.{0,100}$", before):
            return True
    return False


def split_company_values(text: str) -> List[str]:
    """Split clearly compound party values without breaking ordinary names."""
    parts = [part.strip() for part in re.split(r"\s*;\s*", text) if part.strip()]
    if len(parts) > 1:
        return parts
    if " and " not in text.casefold():
        return parts
    candidates = [part.strip() for part in re.split(r"\s+\band\b\s+", text, flags=re.I)]
    if len(candidates) == 2 and all(
        len(part.split()) >= 2 and any(word[:1].isupper() for word in part.split()[1:])
        for part in candidates
    ):
        return candidates
    return parts


_LEGAL_COMPANY_SUFFIX = r"(?:incorporated|inc|llc|llp|lp|corp|corporation|company|co|limited|ltd)"
_LEGAL_COMPANY_END = re.compile(rf"\b{_LEGAL_COMPANY_SUFFIX}\.?$", re.I)
_PART_IDENTIFIER = re.compile(r"Part\s*#\s*[A-Za-z0-9][A-Za-z0-9._/-]*", re.I)


def split_company_product(text: str) -> Optional[Tuple[str, str]]:
    """Separate a legal-name company from a distinct, source-observed product."""
    match = re.match(
        rf"^(.+\b{_LEGAL_COMPANY_SUFFIX}\.?)\s*([,/;(])\s*(.+)$",
        text.strip(),
        re.I,
    )
    if not match:
        return None
    company, separator, product = (part.strip() for part in match.groups())
    if separator == "(":
        if not product.endswith(")"):
            return None
        product = product[:-1].rstrip()
    if (len(company) < 3 or len(product) < 3
            or _LEGAL_COMPANY_END.search(product)
            or re.match(r"^(?:or\s+)?approved\s+equal\b", product, re.I)
            or is_generic_party_phrase(product)):
        return None
    return company, product


# ---------------------------------------------------------------- prompt side
def sanitize_description(desc: str) -> Optional[str]:
    """Strip example strings so the model cannot echo them back as entities.

    Returns None when the description only makes sense with its example; give
    that type an explicit `llm_description` in policy.yaml instead.
    """
    desc = desc.strip()
    if desc[:1] in {"'", '"'}:
        return None
    desc = re.sub(r"\((?:e\.g\.|for example)[^)]*\)", "", desc, flags=re.I)
    desc = re.sub(r"'[^']*'|\"[^\"]*\"", "", desc)
    return re.sub(r"\s+", " ", desc).strip(" ,;:-") or None


def askable_types(policy: Dict) -> Dict[str, str]:
    """Return all semantic types (including keep) that are not pure rule/meta types.
    The LLM should be able to output a 'keep' action for technical content, so we no longer filter out
    entities whose policy action is 'keep'.  Types that belong purely to rule‑ or metadata handling
    (RULE_OR_META_TYPES) remain excluded because they are not meant for the LLM judge pass.
    """
    out = {}
    for name, cfg in policy.get("entity_types", {}).items():
        # Exclude only the rule/meta categories; keep everything else so the LLM can explicitly choose
        if name in RULE_OR_META_TYPES:
            continue
        desc = cfg.get("llm_description") or cfg.get("description", "")
        if desc:
            out[name] = desc
    return out


def build_prompt(types: Dict[str, str], section: str, text: str,
                 profile: Optional[Dict] = None,
                 policy: Optional[Dict] = None) -> str:
    catalog = "\n".join(f"- {name}: {desc}" for name, desc in types.items())
    profile_context = json.dumps(profile or {}, ensure_ascii=False, sort_keys=True)
    policy_context = json.dumps(
        (policy or {}).get("entity_types", {}), ensure_ascii=False, sort_keys=True
    )
    return (
        "You review construction specification text before it is shared outside the company. "
        "Your task is to classify entities exactly, distinguishing standard technical content (to KEEP) "
        "from proprietary/sensitive content (to REDACT, PSEUDONYMIZE, or GENERALIZE).\n\n"
        "IMPORTANT SEMANTIC DIFFERENCE:\n"
        "- Standards, Codes, Materials, & Generic Roles: Things like ASTM A 500, ACI 318, AWS, MasterFormat sections, "
        "or references to 'the Architect', 'the Contractor', 'the Owner', 'Project', 'Shop Drawings', 'testing agency' are safe and MUST be classified under their correct KEEP categories (e.g., astm_ansi_references, code_standards, role_references).\n"
        "- A complete value in the form 'Part #<identifier>' (including identifiers with letters, digits, hyphens, slashes, periods, or underscores) is a technical product/part identifier, not a manufacturer or supplier name. Classify it as materials_products with recommended_action 'keep', basis 'not_sensitive', and no profile_entity_id. Do not include a surrounding manufacturer name in that entity.\n"
        "- Proprietary & Project-specific: Actual company/firm names, specific product lines (e.g., CarbonCast, Thermomass), "
        "real project names, specific location details, and proprietary owner clauses must be classified under their redaction categories with their respective actions.\n\n"
        f"{ENTITY_CLASSIFICATION_RULES}\n"
        f"Allowed entity_type values:\n{catalog}\n\n"
        f"Policy guidance (guardrail, not a substitute for judgment):\n{policy_context}\n\n"
        f"Known document profile:\n{profile_context}\n\n"
        "Rules:\n"
        "- entity_text must be copied exactly from TEXT.\n"
        "- Return company, manufacturer, supplier, product-line, and identifying date names separately.\n"
        "- Keep generic roles, standards bodies, codes, materials, and section titles unless context makes them identifying. "
        "Always classify them as keep types rather than redaction types (e.g. ASTM is 'astm_ansi_references' / action 'keep').\n"
        "- Every proper-noun company, manufacturer, supplier, and branded or trademarked product name is sensitive, "
        "including names inside 'or comparable product' alternative lists and names with no Basis of Design label. "
        "Never keep a name because several alternatives are listed. On a 'Company; Product' line, return the "
        "company and the product as separate entities.\n"
        "- Company, manufacturer, and supplier entities must be proper names. Generic phrases such as "
        "\"manufacturer's standard finish\" or bare roles like \"Owner\" and \"Contractor\" are not entities; classify under role_references and set action to keep.\n"
        "- For each candidate, propose an action and categorical confidence. Also list borderline items in considered_but_kept.\n"
        f"CONTEXT: {section}\n\nTEXT:\n{text}\n"
    )


def entity_schema(types: Iterable[str]) -> Dict:
    """JSON schema with entity_type as an enum (use as Ollama's `format`)."""
    return {
        "type": "object",
        "properties": {"entities": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "entity_text": {"type": "string"},
                "entity_type": {"type": "string", "enum": sorted(types)},
                "recommended_action": {
                    "type": "string",
                    "enum": ["remove", "pseudonymize", "generalize", "keep", "flag"],
                },
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "basis": {"type": "string", "enum": [
                    "identifies_client", "identifies_project", "identifies_vendor",
                    "identifies_person", "commercial_terms", "security",
                    "site_specific", "not_sensitive",
                ]},
                "reason": {"type": "string"},
                "rationale": {"type": "string"},
                "profile_entity_id": {"type": ["string", "null"]},
            },
            "required": [
                "entity_text", "entity_type", "recommended_action", "confidence",
                "basis", "reason", "rationale", "profile_entity_id",
            ],
            "additionalProperties": False,
        }},
        "considered_but_kept": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "entity_text": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["entity_text", "reason"],
            "additionalProperties": False,
        }},
        },
        "required": ["entities", "considered_but_kept"],
        "additionalProperties": False,
    }


# ------------------------------------------------------------ response side
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def normalize_entity_type(raw: str, valid: Iterable[str]) -> Optional[str]:
    """Map near-miss labels onto the enum; return None rather than guess wildly."""
    valid = set(valid)
    slug = _slug(raw or "")
    for cand in (slug, slug + "s", slug.rstrip("s")):
        if cand in valid:
            return cand
    close = difflib.get_close_matches(slug, valid, n=1, cutoff=0.92)
    return close[0] if close else None


def validate_entities(items, valid_types: Iterable[str],
                      echo_labels: Iterable[str] = (), *, source_text: Optional[str] = None,
                      identity_names: Iterable[str] = ()) -> Tuple[List[Dict], List[Tuple[str, str]]]:
    """Split raw LLM output into (usable, [(snippet, reason)]) - nothing vanishes silently."""
    valid_types = set(valid_types)
    echoes = {_slug(label) for label in echo_labels} | valid_types
    good, rejected = [], []
    keep_types = {
        "masterformat_structure", "materials_products", "astm_ansi_references",
        "execution_requirements", "generic_submittals", "code_standards",
        "definitions_abbreviations", "role_references", "generic_manufacturers",
    }
    if not isinstance(items, list):
        return [], [("<entities>", "not a list")]
    for item in items:
        if not isinstance(item, dict):
            rejected.append((repr(item)[:50], "item is not an object"))
            continue
        text = str(item.get("entity_text", "")).strip()
        etype = normalize_entity_type(str(item.get("entity_type", "")), valid_types)
        if etype in COMPANY_TYPES:
            text = re.sub(r"(?:[,;]\s*|\s+)(?:or\s+)?approved\s+equal\.?$", "", text, flags=re.I).rstrip()
        if _PART_IDENTIFIER.fullmatch(text) and "materials_products" in valid_types:
            etype = "materials_products"
            item = {**item, "recommended_action": "keep", "basis": "not_sensitive",
                    "profile_entity_id": None}
        if etype == "basis_of_design" and _LEGAL_COMPANY_END.search(text) and "named_supplier" in valid_types:
            etype = "named_supplier"
            item = {**item, "profile_entity_id": None}
        if len(text) < 3:
            rejected.append((text, "empty or too short"))
        elif etype is None:
            rejected.append((text, f"unknown type {item.get('entity_type')!r}"))
        elif _slug(text) in echoes:
            rejected.append((text, "echoed a policy label, not document text"))
        elif is_generic_role_label(text) and etype not in keep_types:
            rejected.append((text, "generic heading or label, not an identifying value"))
        else:
            company_product = (
                split_company_product(text) if etype in COMPANY_TYPES else None
            )
            if company_product:
                company, product = company_product
                company_type = "named_supplier" if etype == "basis_of_design" and "named_supplier" in valid_types else etype
                product_type = "basis_of_design" if "basis_of_design" in valid_types else "named_supplier"
                split_items = [
                    (company, company_type, item.get("recommended_action", "flag"),
                     item.get("profile_entity_id") if company_type == etype else None),
                    (product, product_type, item.get("recommended_action", "flag"), None),
                ]
            else:
                parts = (
                    split_company_values(text) if etype in COMPANY_TYPES else [text]
                )
                split_items = [
                    (part, etype, item.get("recommended_action", "flag"),
                     item.get("profile_entity_id") if len(parts) == 1 else None)
                    for part in parts
                ]

            for part, part_type, recommended_action, profile_entity_id in split_items:
                if part_type not in valid_types:
                    rejected.append((part, f"classification {part_type} is not configured in policy"))
                    continue
                if part_type in COMPANY_TYPES and is_generic_party_phrase(part):
                    rejected.append((part, "generic role phrase, not a proper name"))
                    continue

                # Filter out pure standard references categorized incorrectly
                if part_type in keep_types and recommended_action != "keep":
                    rejected.append((part, f"{part_type} is technical content and must be kept"))
                    continue

                if (part_type == "site_address" and source_text is not None
                        and not has_site_context(part, source_text, identity_names)):
                    rejected.append((part, "source does not establish a project-site location"))
                    continue

                # Standards designators (ASTM, ACI, PCI, AWS, AASHTO, ASHRAE, etc.) are keep, never basis_of_design or client_specific_standards
                is_standard_reference = bool(re.search(r"\b(?:ASTM|ACI|PCI|AWS|AASHTO|ASHRAE|UL|FM|IBC|NFPA|ADA|ANSI)\b", part, re.I))
                if is_standard_reference and part_type in {"basis_of_design", "client_specific_standards"}:
                    rejected.append((part, "standard references cannot be basis_of_design or client_specific_standards unless combined with client names"))
                    continue

                # Ensure division_28_content has division 28 section identifier context (must contain a 28)
                if part_type == "division_28_content" and not re.search(r"\b28\s*\d{2}\s*\d{2}\b|\b28\b", part):
                    rejected.append((part, "division_28_content must contain or be directly associated with Division 28 identifiers"))
                    continue

                # Reject placeholder phrases
                if re.match(r"^(?:name of|date when|address of|contact details of|signature of)\b", part, re.I):
                    rejected.append((part, "rejected placeholder phrase starting with Name of / Date when / etc."))
                    continue

                # Date sanity: dates_identifying must contain a digit (e.g., year or month day)
                if part_type == "dates_identifying" and not re.search(r"\d", part):
                    rejected.append((part, "dates_identifying must contain numbers representing a date"))
                    continue

                # Site technical movement movements / physical movement values are NOT site identifiers
                if part_type == "site_specifics_technical":
                    # If it's a numeric quantity with movement units, temperature, or wind, reject it
                    if re.search(r"\b\d+\s*(?:deg|degree|f\b|c\b|psi|lbs|%|inch|mm|movement|wind|seismic)\b", part, re.I):
                        rejected.append((part, "technical specs/measurements are not site_specifics_technical"))
                        continue

                good.append({
                    **item,
                    "entity_text": part,
                    "entity_type": part_type,
                    "recommended_action": recommended_action,
                    "confidence": item.get("confidence", "medium"),
                    "basis": item.get("basis", "not_sensitive"),
                    "reason": item.get("reason", item.get("rationale", "")),
                    "profile_entity_id": profile_entity_id,
                })
    return good, rejected


# ------------------------------------------------------- caching / resilience
class DiskCache:
    """One JSON file per (model, prompt version, chunk text); survives crashes."""

    def __init__(self, folder: str, enabled: bool = True):
        self.folder = Path(folder)
        self.enabled = enabled
        if enabled:
            self.folder.mkdir(parents=True, exist_ok=True)

    def key(self, model: str, text: str, namespace: str = "") -> str:
        return hashlib.sha256(
            f"{PROMPT_VERSION}\0{model}\0{namespace}\0{text}".encode()
        ).hexdigest()

    def get(self, key: str):
        if not self.enabled:
            return None
        path = self.folder / f"{key}.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    def put(self, key: str, value) -> None:
        if not self.enabled:
            return
        from ..concurrency import atomic_write_text
        atomic_write_text(self.folder / f"{key}.json", json.dumps(value))


def _split(text: str) -> List[str]:
    lines = text.split("\n")
    if len(lines) > 1:
        mid = len(lines) // 2
        return ["\n".join(lines[:mid]), "\n".join(lines[mid:])]
    cut = text.rfind(" ", 0, len(text) // 2) or len(text) // 2
    return [text[:cut], text[cut:]]


def extract_resilient(call: Callable[[str], List[Dict]], text: str, cache: DiskCache,
                      model: str, min_chars: int = 1200,
                      namespace: str = "") -> Tuple[List[Dict], List[Tuple[str, str]]]:
    """Run `call(text)`; on failure split the chunk rather than resend it unchanged.

    Returns (items, failures). `failures` lists fragments that still failed at
    min_chars - hand those to a human instead of aborting the whole document.
    """
    key = cache.key(model, text, namespace)
    hit = cache.get(key)
    if hit is not None:
        return hit, []
    try:
        items = call(text)
    except Exception as exc:  # timeout, bad JSON, HTTP error ...
        if len(text) <= min_chars:
            return [], [(text[:60].replace("\n", " "), str(exc))]
        items, failures = [], []
        for part in _split(text):
            got, bad = extract_resilient(
                call, part, cache, model, min_chars, namespace
            )
            items += got
            failures += bad
        if not failures:
            if items:
                cache.put(key, items)
        return items, failures
    cache.put(key, items)
    return items, []