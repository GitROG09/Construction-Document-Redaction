"""
Deterministic rule-based detection using regex patterns and keyword matching.
"""
import re
import math
import yaml
from functools import wraps
from typing import List, Dict, Any, Optional
from ..models.document import Document, Span, SpanRangeIndex
from ..models.finding import Finding
from ..models.enums import ActionType, DetectionSource, EntityType
from ..llm.hardening import is_generic_party_phrase
from .supplier_candidates import (
    candidate_evidence,
    candidate_route,
    candidate_matches,
    is_generic_supplier_candidate,
    looks_like_proper_name,
    preserve_line_boundaries,
    site_location_candidates,
    score_evidence,
    unexplained_candidates,
    us_city_names,
    is_common_technical_word,
)
from .identity import organization_id
from .propagator import AliasPropagator
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

MFR_LINE = re.compile(
    r"^\s*(?:[A-Za-z]|\d+)\.\s*(?:\(Basis[- ]of[- ]Design\)\s*)?"
    r"(?P<company>[A-Z][^;:]{2,80}?)\s*[;,]\s*"
    r"(?P<product>[A-Z][^.]{2,80})\.?\s*$"
)
_MANUFACTURER_CUE = re.compile(
    r"\b(?:manufacturers?|products?)\s*:|provide\s+one\s+of\s+the\s+following",
    re.I,
)
_HEADING = re.compile(
    r"^\s*(?:PART\s+[123]\b|\d+(?:\.\d+)*\s+[A-Z][A-Za-z0-9 /&,().-]{2,}"
    r"|[A-Z][A-Z0-9 /&,().-]{2,}:)"
    r"(?:\s*[-:]\s*[A-Z][A-Z0-9 /&,().-]*)?\s*$"
)


def _indexed_spans(method):
    @wraps(method)
    def indexed(detector, document, *args, **kwargs):
        previous = getattr(detector, "_span_range_index", None)
        previous_text = getattr(detector, "_line_text_snapshot", None)
        detector._span_range_index = (
            previous if previous is not None and previous.source_spans is document.spans
            else SpanRangeIndex(document.spans)
        )
        detector._line_text_snapshot = (
            previous_text if previous_text is not None and previous_text[0] is document
            else None
        )
        try:
            return method(detector, document, *args, **kwargs)
        finally:
            detector._span_range_index = previous
            detector._line_text_snapshot = previous_text
    return indexed


class RuleDetector:
    """Detects entities using predefined regex patterns and keyword lists."""

    def __init__(self, rules_path: str = "configs/rules.yaml",
                 rule_confidence: float = 0.95):
        """
        Initialize the rule detector with patterns from YAML file.

        Args:
            rules_path: Path to the rules YAML file
        """
        self.rules = self._load_rules(rules_path)
        self.rule_confidence = rule_confidence
        self.compiled_patterns = self._compile_patterns()
        logger.info(f"RuleDetector initialized with {len(self.compiled_patterns)} pattern categories")

    def _load_rules(self, rules_path: str) -> Dict[str, Any]:
        """Load rules from YAML file."""
        try:
            with open(rules_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Rules file not found at {rules_path}, using empty rules")
            return {}
        except Exception as e:
            logger.error(f"Error loading rules: {e}")
            return {}

    def _compile_patterns(self) -> Dict[str, List[Dict[str, Any]]]:
        """Compile regex patterns for efficient matching."""
        compiled = {}

        # Compile regex patterns
        regex_patterns = {
            'email': self.rules.get('email_pattern'),
            'url': self.rules.get('url_pattern'),
            'fax': self.rules.get('fax_pattern')
        }

        # Phone patterns
        phone_patterns = self.rules.get('phone_patterns', [])
        for i, pattern in enumerate(phone_patterns):
            regex_patterns[f'phone_{i}'] = pattern

        # Permit patterns
        permit_patterns = self.rules.get('permit_patterns', [])
        for i, pattern in enumerate(permit_patterns):
            regex_patterns[f'permit_{i}'] = pattern

        # PE patterns
        pe_patterns = self.rules.get('pe_patterns', [])
        for i, pattern in enumerate(pe_patterns):
            regex_patterns[f'pe_{i}'] = pattern

        # Project number patterns
        project_patterns = self.rules.get('project_number_patterns', [])
        for i, pattern in enumerate(project_patterns):
            regex_patterns[f'project_{i}'] = pattern

        # Contract patterns
        contract_patterns = self.rules.get('contract_number_patterns', [])
        for i, pattern in enumerate(contract_patterns):
            regex_patterns[f'contract_{i}'] = pattern

        # Address patterns
        address_patterns = self.rules.get('address_patterns', [])
        for i, pattern in enumerate(address_patterns):
            regex_patterns[f'address_{i}'] = pattern

        # Dollar patterns
        dollar_patterns = self.rules.get('dollar_patterns', [])
        for i, pattern in enumerate(dollar_patterns):
            regex_patterns[f'dollar_{i}'] = pattern

        date_patterns = self.rules.get('date_patterns', [])
        for i, pattern in enumerate(date_patterns):
            regex_patterns[f'date_{i}'] = pattern

        # Compile all regex patterns
        for pattern_name, pattern in regex_patterns.items():
            if pattern:
                try:
                    pattern_options = pattern if isinstance(pattern, dict) else {}
                    pattern = pattern_options.get("pattern", pattern)
                    configured_flags = pattern_options.get("flags", "IGNORECASE")
                    flags = (
                        re.IGNORECASE
                        if "IGNORECASE" in str(configured_flags).upper()
                        and not pattern_options.get("case_sensitive", False)
                        else 0
                    )
                    # Check if pattern already has inline flags
                    if pattern.startswith('(?i)'):
                        # Remove the inline flag and compile with re.IGNORECASE
                        # re.compile doesn't support inline flags not at the start if multiple patterns are combined,
                        # but here we compile individually.
                        # However, for Python 3.11+, global flags must be at the start.
                        # We'll strip it and use re.IGNORECASE.
                        clean_pattern = pattern[4:]
                        compiled_pattern = re.compile(clean_pattern, flags | re.IGNORECASE)
                    else:
                        compiled_pattern = re.compile(pattern, flags)

                    compiled.setdefault('regex', []).append({
                        'name': pattern_name,
                        'pattern': compiled_pattern,
                        'original': pattern
                    })
                except re.error as e:
                    logger.warning(f"Failed to compile pattern {pattern_name}: {e}")

        # Compile keyword lists
        keyword_lists = {
            'entity_keywords': self.rules.get('entity_keywords', {}),
            'security_keywords': self.rules.get('security_keywords', []),
            'basis_of_design_indicators': self.rules.get('basis_of_design_indicators', []),
            'client_standards_indicators': self.rules.get('client_standards_indicators', []),
            'site_specific_indicators': self.rules.get('site_specific_indicators', []),
            'header_footer_indicators': self.rules.get('header_footer_indicators', []),
            'watermark_indicators': self.rules.get('watermark_indicators', []),
            'revision_indicators': self.rules.get('revision_indicators', [])
        }

        for category, keywords in keyword_lists.items():
            if isinstance(keywords, dict):
                # Handle entity_keywords which is a dict of subcategories
                for subcategory, sublist in keywords.items():
                    compiled.setdefault('keywords', []).append({
                        'name': f'{category}_{subcategory}',
                        'keywords': [k.lower() for k in sublist],
                        'category': category,
                        'subcategory': subcategory
                    })
            elif isinstance(keywords, list):
                compiled.setdefault('keywords', []).append({
                    'name': category,
                    'keywords': [k.lower() for k in keywords],
                    'category': category
                })

        return compiled

    @_indexed_spans
    def detect(self, document: 'Document') -> List[Finding]:
        """
        Detect entities in document using rule-based patterns.

        Args:
            document: Document object to analyze

        Returns:
            List of Finding objects
        """
        findings = []

        # Regex-based detection
        findings.extend(self._detect_regex(document))
        findings.extend(self._detect_manufacturer_lines(document))
        findings.extend(self._detect_labeled_values(document))
        findings.extend(self._detect_professional_register(document))
        findings.extend(self._detect_site_addresses(document))
        findings.extend(self._detect_client_standards(document))
        findings.extend(self._detect_explicit_aliases(document))
        furniture = self._detect_repeated_furniture(document, findings)
        findings.extend(furniture)
        findings.extend(self._detect_header_identifiers(document, furniture))

        logger.info(f"RuleDetector found {len(findings)} potential entities")
        return findings

    def _detect_explicit_aliases(self, document: 'Document') -> List[Finding]:
        """Link an organization to abbreviations explicitly evidenced in the PDF."""
        text = self._get_full_text(document)
        organizations = [
            match for match in candidate_matches(text)
            if re.search(
                r"\b(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|LP|LLP)\b",
                match.group(),
                re.I,
            )
        ]
        findings = []
        acronym_matches = {}
        seen_aliases = set()
        for organization in organizations:
            value = organization.group().strip()
            entity_id = organization_id(value)
            aliases = []
            suffix = text[organization.end():organization.end() + 50]
            abbreviation = re.match(
                r"\s*\(([A-Z][A-Z0-9&.-]{1,11})\)", suffix
            )
            if abbreviation:
                alias_start = organization.end() + abbreviation.start(1)
                alias_end = organization.end() + abbreviation.end(1)
                aliases.append((abbreviation.group(1), alias_start, alias_end))

            words = re.findall(r"[A-Za-z0-9]+", value)
            suffix_words = {
                "inc", "incorporated", "llc", "corp", "corporation", "company",
                "limited", "ltd", "lp", "llp", "product", "products",
            }
            initials = "".join(
                "CO" if word.casefold() == "co" else word[0]
                for word in words
                if word.casefold() not in suffix_words
            ).casefold()
            if 3 <= len(initials) <= 8:
                if initials not in acronym_matches:
                    acronym_pattern = re.compile(
                        r"(?<![A-Za-z0-9])" + re.escape(initials)
                        + r"(?![A-Za-z0-9])",
                        re.I,
                    )
                    acronym_matches[initials] = [
                        (
                            alias_match.group(),
                            alias_match.start(),
                            alias_match.end(),
                        )
                        for alias_match in acronym_pattern.finditer(text)
                        if alias_match.group().isupper()
                    ]
                aliases.extend(acronym_matches[initials])
            context_start = max(0, organization.start() - 150)
            context_end = min(len(text), organization.end() + 150)
            for domain_match in re.finditer(
                r"@[A-Za-z0-9.-]+\.([A-Za-z]{2,})|\b([A-Za-z0-9.-]+)\.[A-Za-z]{2,}\b",
                text[context_start:context_end],
            ):
                domain = (domain_match.group(0).lstrip("@") or "").split(".", 1)[0]
                if initials and domain.casefold() == initials:
                    absolute_start = context_start + domain_match.start()
                    aliases.append((domain, absolute_start, absolute_start + len(domain)))

            for alias, start, end in aliases:
                alias_key = (entity_id, alias, start, end)
                if alias_key in seen_aliases:
                    continue
                seen_aliases.add(alias_key)
                spans = self._find_spans_for_text_range(document, start, end)
                if spans:
                    findings.append(Finding(
                        entity_text=alias,
                        entity_type=EntityType.NAMED_SUPPLIER,
                        source=DetectionSource.RULE,
                        confidence=0.9,
                        reason=f"Alias explicitly linked to {value}",
                        spans=spans,
                        occurrences=[spans],
                        entity_id=entity_id,
                        evidence={"explicit_alias": True},
                    ))
        unique = {}
        for finding in findings:
            key = (
                finding.entity_id,
                finding.entity_text.casefold(),
                tuple((span.page_number, span.start_char, span.end_char)
                      for span in finding.spans),
            )
            unique.setdefault(key, finding)
        return list(unique.values())

    @_indexed_spans
    def detect_scored_candidates(
        self,
        document: 'Document',
        *,
        known_terms: Optional[List[str]] = None,
        auto_threshold: float = 0.85,
        drop_threshold: float = 0.25,
    ) -> List[Finding]:
        """Find supplier/product/location candidates and annotate evidence-based routes."""
        text = preserve_line_boundaries(self._get_full_text(document), document.spans)
        weights = self.rules.get("candidate_weights")
        records = {}
        for match in candidate_matches(text):
            records[(match.start(), match.end())] = {
                "text": match.group(),
                "start": match.start(),
                "end": match.end(),
            }
        for candidate in unexplained_candidates(
            text, known_terms or [], weights=weights
        ):
            records.setdefault(
                (candidate["start"], candidate["end"]), candidate
            )
        for candidate in site_location_candidates(
            text,
            self.rules.get("site_location_cues", []),
            known_terms or [],
            weights=weights,
        ):
            records[(candidate["start"], candidate["end"])] = candidate

        findings = []
        for candidate in records.values():
            start, end = candidate["start"], candidate["end"]
            value = candidate["text"].strip()
            evidence = dict(candidate.get("evidence") or candidate_evidence(
                text, start, end
            ))
            if evidence.get("allowlist"):
                continue
            entity_type = EntityType(
                candidate.get("entity_type")
                or (
                    "basis_of_design"
                    if evidence.get("bod_context")
                    else "named_supplier"
                )
            )
            score = candidate.get("score", score_evidence(
                evidence, weights
            ))
            route = candidate_route(
                score, auto_threshold=auto_threshold,
                drop_threshold=drop_threshold,
            )
            if route == "auto" and entity_type == EntityType.BASIS_OF_DESIGN:
                route = "verify"
            if route == "drop":
                continue
            spans = self._find_spans_for_text_range(document, start, end)
            if not spans:
                continue
            evidence["route"] = route
            findings.append(Finding(
                entity_text=value,
                entity_type=entity_type,
                source=DetectionSource.RULE,
                confidence=score,
                reason=f"Rule candidate routed to {route} using evidence signals",
                spans=spans,
                occurrences=[spans],
                context_snippet=self._get_context_snippet(
                    document, start, end, 100
                ),
                evidence=evidence,
                entity_id=(
                    organization_id(value)
                    if entity_type.value in {
                        "owner_client_name", "architect_firm_name",
                        "engineer_firm_name", "consultant_firm_name",
                        "cm_gc_firm_name", "commissioning_agent_name",
                        "named_subcontractor", "named_supplier", "basis_of_design",
                    }
                    else None
                ),
            ))
        return findings

    @_indexed_spans
    def detect_lexicon_matches(
        self, document: 'Document', matches: List[Dict[str, Any]]
    ) -> List[Finding]:
        """Convert active learned-name matches into exact span-backed findings."""
        findings = []
        for match in matches:
            try:
                entity_type = EntityType(match["entity_type"])
                action = ActionType(match["action"])
            except (KeyError, ValueError):
                continue
            start, end = match["start"], match["end"]
            spans = self._find_spans_for_text_range(document, start, end)
            if not spans:
                continue
            findings.append(Finding(
                entity_text=match.get("matched_text", match.get("text", "")),
                entity_type=entity_type,
                source=DetectionSource.RULE,
                confidence=0.99 if match.get("source") == "human" else 0.9,
                reason="Matched an active learned lexicon entry",
                spans=spans,
                occurrences=[spans],
                context_snippet=self._get_context_snippet(
                    document, start, end, 100
                ),
                learned_action=action,
                evidence={"lexicon": True, "lexicon_source": match.get("source"),
                          "lexicon_canonical": match.get("text"),
                          "alias_conflict": match.get("alias_conflict", False)},
                entity_id=(
                    organization_id(match.get("text", match.get("matched_text", "")))
                    if not match.get("alias_conflict") and entity_type.value in {
                        "owner_client_name", "architect_firm_name",
                        "engineer_firm_name", "consultant_firm_name",
                        "cm_gc_firm_name", "commissioning_agent_name",
                        "named_subcontractor", "named_supplier",
                    }
                    else None
                ),
            ))
        return findings

    def _detect_labeled_values(self, document: 'Document') -> List[Finding]:
        """Extract party names from explicit role labels rather than the labels themselves."""
        label_types = {
            "owner": EntityType.OWNER_CLIENT_NAME,
            "client": EntityType.OWNER_CLIENT_NAME,
            "architect": EntityType.ARCHITECT_FIRM_NAME,
            "engineer": EntityType.ENGINEER_FIRM_NAME,
            "consultant": EntityType.CONSULTANT_FIRM_NAME,
            "construction manager": EntityType.CM_GC_FIRM_NAME,
            "general contractor": EntityType.CM_GC_FIRM_NAME,
            "commissioning agent": EntityType.COMMISSIONING_AGENT_NAME,
            "prepared by": EntityType.SPEC_WRITER_NAME,
            "reviewed by": EntityType.REVIEWER_NAME,
            "checked by": EntityType.REVIEWER_NAME,
            "approved by": EntityType.REVIEWER_NAME,
            "basis of design": EntityType.BASIS_OF_DESIGN,
            "bod": EntityType.BASIS_OF_DESIGN,
            "project address": EntityType.SITE_ADDRESS,
            "site address": EntityType.SITE_ADDRESS,
        }
        full_text = preserve_line_boundaries(
            self._get_full_text(document), document.spans
        )
        full_text = full_text.translate(str.maketrans({
            "\u200b": " ", "\ufeff": " ", "\u2060": " ",
        }))
        party_types = {
            EntityType.OWNER_CLIENT_NAME, EntityType.ARCHITECT_FIRM_NAME,
            EntityType.ENGINEER_FIRM_NAME, EntityType.CONSULTANT_FIRM_NAME,
            EntityType.CM_GC_FIRM_NAME, EntityType.COMMISSIONING_AGENT_NAME,
        }
        findings = []
        for label, entity_type in label_types.items():
            pattern = re.compile(
                rf"(?im)^[ \t]*(?:(?:[A-Z]|\d+(?:\.\d+)*)[.)][ \t]+)?"
                rf"{re.escape(label)}(?:['\u2019]s)?(?:[ \t]+name)?"
                rf"[ \t]*:[ \t]*(?P<value>[^\r\n;]+)"
            )
            for match in pattern.finditer(full_text):
                start, end = match.span("value")
                value = " ".join(match.group("value").strip().rstrip(".,;").split())
                named_party = (
                    entity_type in party_types
                    and bool(re.search(r"[A-Z]", value))
                    and not is_generic_party_phrase(value)
                )
                if not named_party and not looks_like_proper_name(value) and not re.search(r"\d", value):
                    continue
                spans = self._find_spans_for_text_range(document, start, end)
                if spans:
                    evidence = {"role_label": label}
                    confidence = self.rule_confidence
                    if entity_type == EntityType.BASIS_OF_DESIGN:
                        evidence.update({
                            "bod_context": True,
                            "route": "verify",
                        })
                        confidence = score_evidence(
                            evidence, self.rules.get("candidate_weights")
                        )
                    findings.append(Finding(
                        entity_text=value,
                        entity_type=entity_type,
                        source=DetectionSource.RULE,
                        confidence=confidence,
                        reason=f"Named value follows the {label} label",
                        spans=spans,
                        occurrences=[spans],
                        context_snippet=self._get_context_snippet(
                            document, start, end, 100
                        ),
                        evidence=evidence,
                    ))
        entities = {
            (finding.entity_type, finding.entity_text): {
                "canonical": finding.entity_text,
                "entity_type": EntityType(finding.entity_type).value,
                "id": organization_id(finding.entity_text),
            }
            for finding in findings if finding.entity_type in party_types
        }
        findings.extend(AliasPropagator().propagate(
            document, {"entities": list(entities.values())}
        ))
        return findings

    def _detect_professional_register(self, document: 'Document') -> List[Finding]:
        text = preserve_line_boundaries(self._get_full_text(document), document.spans)
        license_pattern = re.compile(
            r"\b(?:License|Registration|Certificate)\s*(?:No\.?|Number|#)?\s*[:.]?\s*(?P<number>\d{3,8})\b", re.I,
        )
        role_pattern = re.compile(
            r"\b(?:(?:Structural|Civil|Mechanical|Electrical|Consulting)\s+)?"
            r"(?P<role>Architect|Engineer|Registrant)\s*:", re.I,
        )
        name_pattern = re.compile(
            r"(?m)^[ \t]*(?:\d{1,2}[.)][ \t]*)?"
            r"(?P<name>[A-Z][A-Za-z'.-]+(?:[ \t]+(?:[A-Z]\.|[A-Z][A-Za-z'.-]+)){1,4})[ \t]*$",
        )
        next_row_pattern = re.compile(r"\s*(?:\d{1,2}[.)]\s*)?")
        findings = []
        seal_pages = {span.page_number for span in document.spans if span.image_kind == "professional_seal"}
        firm_pattern = re.compile(
            r"(?m)^[ \t]*(?P<name>[^\r\n:;]{2,120})[ \t]*\r?\n[ \t]*"
            r"(?P<role>(?:(?:Structural|Civil|Mechanical|Electrical|Plumbing|Landscape|Consulting)[ \t]+)?"
            r"(?:Engineer|Architect))[ \t]*$"
        )
        for match in firm_pattern.finditer(text):
            name = match.group("name").strip()
            if (not re.search(r"[A-Z]", name) or is_generic_party_phrase(name)
                    or re.fullmatch(r"(?i)(?:(?:trade|general|specialty|qualified|licensed|registered|professional)\s+)?"
                                    r"(?:contractor|subcontractor|installer|manufacturer|supplier|engineer|architect|consultant)", name)
                    or all(is_common_technical_word(word) for word in name.split())):
                continue
            spans = self._find_spans_for_text_range(document, *match.span("name"))
            role_spans = self._find_spans_for_text_range(document, *match.span("role"))
            pages = {span.page_number for span in spans + role_spans}
            if not spans or not role_spans or len(pages) != 1 or not pages <= seal_pages:
                continue
            role = match.group("role")
            findings.append(Finding(
                entity_text=name,
                entity_type=(EntityType.ARCHITECT_FIRM_NAME if role.endswith("Architect")
                             else EntityType.ENGINEER_FIRM_NAME),
                source=DetectionSource.RULE, confidence=self.rule_confidence,
                spans=spans, occurrences=[spans], entity_id=organization_id(name),
                reason="Possible named firm above a professional role on a confirmed seal page",
                evidence={"role_label": role, "professional_seal_page": True, "route": "verify"},
                context_snippet=self._get_context_snippet(document, *match.span(), 100),
            ))
        for match in name_pattern.finditer(text):
            roles = list(role_pattern.finditer(text, max(0, match.start() - 600), match.start()))
            if not roles:
                continue
            next_row = next_row_pattern.match(text, match.end())
            license_match = license_pattern.match(text, next_row.end())
            if not license_match:
                continue
            name = match.group("name")
            if is_generic_party_phrase(name) or all(is_common_technical_word(word) for word in name.split()):
                continue
            spans = self._find_spans_for_text_range(document, *match.span("name"))
            if not spans or any(span.is_ocr for span in spans):
                continue
            license_spans = self._find_spans_for_text_range(document, *license_match.span("number"))
            role_spans = self._find_spans_for_text_range(document, roles[-1].start(), roles[-1].end())
            if not license_spans or not role_spans or len({
                span.page_number for span in spans + license_spans + role_spans
            }) != 1:
                continue
            role = roles[-1].group("role").casefold()
            entity_type = EntityType.ARCHITECT_OF_RECORD_NAME if role == "architect" else EntityType.REGISTRANT_NAME
            findings.append(Finding(
                entity_text=name, entity_type=entity_type, source=DetectionSource.RULE,
                confidence=self.rule_confidence, spans=spans, occurrences=[spans],
                learned_action=ActionType.REMOVE, rule_auto_eligible=True,
                reason="Named design professional is corroborated by a role and license record",
                evidence={"licensed_professional": True, "role_label": role},
            ))
            if license_spans:
                findings.append(Finding(
                    entity_text=license_match.group("number"), entity_type=EntityType.PROFESSIONAL_SEAL,
                    source=DetectionSource.RULE, confidence=self.rule_confidence,
                    spans=license_spans, occurrences=[license_spans], learned_action=ActionType.REMOVE,
                    rule_auto_eligible=True, reason="License value belongs to a named design professional",
                    evidence={"license_number": True, "licensed_professional": True},
                ))
        people = [finding for finding in findings if finding.entity_type in {
            EntityType.ARCHITECT_OF_RECORD_NAME, EntityType.REGISTRANT_NAME,
        }]
        propagated = AliasPropagator().propagate(document, {"entities": [{
            "canonical": finding.entity_text, "entity_type": str(finding.entity_type), "aliases": [],
        } for finding in people]})
        propagated_keys = {(finding.entity_type, finding.entity_text) for finding in propagated}
        findings = [finding for finding in findings
                    if (finding.entity_type, finding.entity_text) not in propagated_keys]
        for finding in propagated:
            finding.confidence = self.rule_confidence
            finding.learned_action = ActionType.REMOVE
            finding.rule_auto_eligible = True
            finding.evidence = {**finding.evidence, "licensed_professional": True}
            findings.append(finding)
        for span in document.spans:
            if span.image_kind == "professional_seal":
                findings.append(Finding(
                    entity_text="Professional seal", entity_type=EntityType.PROFESSIONAL_SEAL,
                    source=DetectionSource.RULE, confidence=1.0, spans=[span], occurrences=[[span]],
                    learned_action=ActionType.REMOVE, rule_auto_eligible=True,
                    reason="Complete seal image on a professional register beside a license record",
                    evidence={"complete_image": True, "licensed_professional": True},
                ))
        return findings

    def _detect_site_addresses(self, document: 'Document') -> List[Finding]:
        text = preserve_line_boundaries(self._get_full_text(document), document.spans)
        findings = []
        for candidate in site_location_candidates(text):
            if not any(candidate.get("evidence", {}).get(key) for key in ("postal_address", "city_state")):
                continue
            spans = self._find_spans_for_text_range(
                document, candidate["start"], candidate["end"]
            )
            if not spans or len({span.page_number for span in spans}) != 1:
                continue
            findings.append(Finding(
                entity_text=" ".join(candidate["text"].split()),
                entity_type=EntityType.SITE_ADDRESS,
                source=DetectionSource.RULE,
                confidence=self.rule_confidence,
                reason="Explicit postal address or city/state location",
                spans=spans,
                occurrences=[spans],
                evidence=candidate["evidence"],
            ))
        lines = defaultdict(list)
        for span in document.spans:
            if span.page_number <= 3:
                lines[(span.page_number, span.block_number, span.line_number)].append(span)
        line_values = [
            (page, " ".join(span.text for span in sorted(spans, key=lambda item: item.word_number)))
            for (page, _, _), spans in lines.items()
        ]
        identity_pages = {
            page for page, value in line_values
            if re.fullmatch(r"Specifications?|Project\s+(?:Manual|Information|Identity)", value, re.I)
        }
        cities = us_city_names()
        confirmed = {
            value for page, value in line_values
            if page in identity_pages and value.casefold() in cities
            and value.casefold() not in {"reading", "mobile"}
        }
        if confirmed:
            propagated = AliasPropagator().propagate(document, {"entities": [
                {"canonical": value, "entity_type": EntityType.SITE_ADDRESS.value}
                for value in sorted(confirmed)
            ]})
            findings.extend(finding.model_copy(update={
                "source": DetectionSource.RULE,
                "confidence": self.rule_confidence,
                "reason": "Isolated gazetteer city in a front-matter identity block",
                "evidence": {"standalone_city": True, "front_matter": True},
                "rule_auto_eligible": True,
            }) for finding in propagated)
        return findings

    def _detect_client_standards(self, document: 'Document') -> List[Finding]:
        """Find named standards or templates tied to an owner/client."""
        full_text = self._get_full_text(document)
        pattern = re.compile(
            r"\b(?:per|under|following|comply\s+with)\s+"
            r"(?P<value>(?:[A-Z][A-Za-z0-9&'.-]*\s+){0,5}"
            r"(?:Owner|Client|University|College|Hospital|District|Department)"
            r"(?:'s)?\s+(?:Design\s+)?(?:Standards|Requirements|Guidelines|Template))\b",
            re.I,
        )
        findings = []
        for match in pattern.finditer(full_text):
            start, end = match.span("value")
            value = match.group("value").strip()
            spans = self._find_spans_for_text_range(document, start, end)
            if spans:
                evidence = candidate_evidence(full_text, start, end)
                score = score_evidence(
                    evidence, self.rules.get("candidate_weights")
                )
                findings.append(Finding(
                    entity_text=value,
                    entity_type=EntityType.CLIENT_SPECIFIC_STANDARDS,
                    source=DetectionSource.RULE,
                    confidence=score,
                    reason="Client-specific standards phrase",
                    spans=spans,
                    occurrences=[spans],
                    context_snippet=self._get_context_snippet(
                        document, start, end, 100
                    ),
                    evidence={
                        **evidence,
                        "route": candidate_route(score),
                    },
                ))
        return findings

    @_indexed_spans
    def detect_uncovered_candidates(
        self,
        document: 'Document',
        findings: List[Finding],
        profile: Optional[Dict[str, Any]] = None,
        considered_but_kept: Optional[List[Dict[str, Any]]] = None,
        explicit_keep: Optional[List[Finding]] = None,
    ) -> List[Finding]:
        """Queue uncovered legal-name, trademark, and profile candidates."""
        text = self._get_full_text(document)
        candidate_text = preserve_line_boundaries(text, document.spans)
        candidates = [
            (match.start(), match.end(), match.group(), True)
            for match in candidate_matches(candidate_text)
        ]

        entity_ids = {}
        profile = profile or {}
        for entity in profile.get("entities", []):
            if not isinstance(entity, dict) or not entity.get("id"):
                continue
            for name in [entity.get("canonical", ""), *entity.get("aliases", [])]:
                if isinstance(name, str) and name.strip():
                    entity_ids[" ".join(name.split()).casefold()] = entity["id"]

        named_values = []
        for relation in profile.get("product_to_company", []):
            if not isinstance(relation, dict):
                continue
            for key in ("company", "product"):
                value = relation.get(key)
                if isinstance(value, str) and value.strip():
                    named_values.append(value)
        for item in considered_but_kept or []:
            value = item.get("entity_text") if isinstance(item, dict) else item
            if isinstance(value, str) and looks_like_proper_name(value):
                named_values.append(value)

        for value in dict.fromkeys(named_values):
            words = value.split()
            if not words:
                continue
            pattern = re.compile(
                r"(?<![A-Za-z0-9])"
                + r"[ \t]+".join(re.escape(word) for word in words)
                + r"(?![A-Za-z0-9])",
                re.I,
            )
            candidates.extend(
                (match.start(), match.end(), match.group(), False)
                for match in pattern.finditer(candidate_text)
            )

        covered = {
            (span.page_number, span.start_char)
            for finding in findings
            if not self._finding_is_keep(finding)
            for span in finding.spans
        }
        kept_coverage = {
            (span.page_number, span.start_char)
            for finding in explicit_keep or []
            for span in finding.spans
        }
        results = []
        seen = set()
        for start, end, entity_text, strong_evidence in sorted(candidates):
            occurrence = self._find_spans_for_text_range(document, start, end)
            if not occurrence:
                continue
            pages = {span.page_number for span in occurrence}
            if len(pages) != 1:
                continue
            if (
                not strong_evidence
                and all(
                    (span.page_number, span.start_char) in kept_coverage
                    for span in occurrence
                )
            ):
                continue
            if all((span.page_number, span.start_char) in covered for span in occurrence):
                continue
            key = (
                entity_text.casefold(),
                tuple((span.page_number, span.start_char) for span in occurrence),
            )
            if key in seen:
                continue
            seen.add(key)
            entity_id = entity_ids.get(" ".join(entity_text.split()).casefold())
            results.append(Finding(
                entity_text=entity_text,
                entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.RULE,
                confidence=0.7,
                reason="Uncovered organization/trademark candidate",
                spans=occurrence,
                occurrences=[occurrence],
                llm_action=ActionType.FLAG,
                entity_id=entity_id,
            ))
        return results

    @staticmethod
    def _finding_is_keep(finding: Finding) -> bool:
        action = finding.recommended_action or finding.llm_action
        return action == ActionType.KEEP or action == ActionType.KEEP.value

    def _detect_manufacturer_lines(self, document: 'Document') -> List[Finding]:
        """Detect company/product pairs in contextual manufacturer option lists."""
        grouped = defaultdict(list)
        for span in document.spans:
            grouped[(span.page_number, span.block_number, span.line_number)].append(span)
        lines = []
        for (_, _, _), spans in grouped.items():
            spans.sort(key=lambda span: span.word_number)
            lines.append((min(span.start_char for span in spans), spans))
        lines.sort(key=lambda item: item[0])

        active = False
        findings = []
        for _, spans in lines:
            line_text = " ".join(span.text for span in spans)
            if _MANUFACTURER_CUE.search(line_text):
                active = True
                continue
            if _HEADING.match(line_text):
                active = False
                continue
            if not active:
                continue
            match = MFR_LINE.match(line_text)
            if not match:
                continue

            offsets = []
            cursor = 0
            for span in spans:
                offsets.append((cursor, cursor + len(span.text), span))
                cursor += len(span.text) + 1
            for group_name in ("company", "product"):
                start, end = match.span(group_name)
                matched_spans = [
                    span for left, right, span in offsets
                    if left < end and right > start
                ]
                if not matched_spans:
                    continue
                value = match.group(group_name).strip().rstrip(".,;")
                if is_generic_supplier_candidate(value):
                    continue
                findings.append(Finding(
                    entity_text=value,
                    entity_type=EntityType.NAMED_SUPPLIER if group_name == "company" else EntityType.BASIS_OF_DESIGN,
                    source=DetectionSource.RULE,
                    confidence=self.rule_confidence,
                    reason="Company/product found in a manufacturer options list",
                    spans=matched_spans,
                    occurrences=[matched_spans],
                    llm_action=ActionType.FLAG,
                    context_snippet=line_text,
                    evidence={"manufacturer_option": True, "route": "verify"},
                ))
        return findings

    def _detect_repeated_furniture(self, document: 'Document', identity_findings=None) -> List[Finding]:
        """Detect repeated page furniture independently of fixed page zones."""
        addresses = {
            " ".join(finding.entity_text.split()).casefold()
            for finding in (identity_findings if identity_findings is not None
                            else self._detect_site_addresses(document))
            if finding.entity_type == EntityType.MAILING_ADDRESS or (
                finding.entity_type == EntityType.SITE_ADDRESS
                and finding.evidence.get("postal_address")
            )
        }
        spans_by_page = defaultdict(list)
        for span in document.spans:
            spans_by_page[span.page_number].append(span)
        lines = defaultdict(list)
        for page in range(1, document.page_count + 1):
            page_spans = spans_by_page[page]
            grouped = defaultdict(list)
            for span in page_spans:
                grouped[(span.block_number, span.line_number)].append(span)
            for line_spans in grouped.values():
                line_spans.sort(key=lambda s: s.word_number)
                if document.page_heights and not self._in_margin_band(
                        line_spans, document.page_heights[page - 1]):
                    continue
                text = " ".join(s.text for s in line_spans).strip()
                if not text:
                    continue
                normalized = re.sub(r"\d+", "#", " ".join(text.split())).casefold()
                y_bucket = round(min(s.bbox[1] for s in line_spans) / 6.0)
                lines[(normalized, y_bucket)].append((page, text, line_spans))

        minimum = max(2, math.ceil(document.page_count * 0.5))
        findings = []
        for (normalized, _), hits in lines.items():
            findings.extend(self._detect_sensitive_furniture_parts(hits))
            pages = {hit[0] for hit in hits}
            if len(pages) < minimum:
                continue
            representative = hits[0][1]
            occurrences = [hit[2] for hit in hits]
            spans = [span for occurrence in occurrences for span in occurrence]
            identity_groups = defaultdict(list)
            for _, value, line_spans in hits:
                prefix = " ".join(value.split()).casefold().rstrip(".,")
                if re.fullmatch(r"\d{1,6}[a-z]?\s+[a-z][a-z\s.'-]{1,79}", prefix) and any(
                    address.startswith(prefix + " ") and address[len(prefix):].split()[0].strip(".,") in {
                        "street", "st", "avenue", "ave", "road", "rd", "boulevard", "blvd",
                        "lane", "ln", "drive", "dr", "court", "ct", "place", "pl", "way",
                    } for address in addresses
                ):
                    identity_groups[value].append(line_spans)
            for value, groups in identity_groups.items():
                findings.append(Finding(
                    entity_text=value,
                    entity_type=EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
                    source=DetectionSource.RULE,
                    confidence=self.rule_confidence,
                    reason="Repeated margin identity corroborated by a full postal address",
                    spans=[span for group in groups for span in group],
                    occurrences=groups,
                    rule_auto_eligible=True,
                    evidence={"address_backed_header": True},
                ))
            # Keep the complete furniture line as context, but create
            # separate findings for only the sensitive subranges.
            findings.append(Finding(
                entity_text=representative,
                entity_type=EntityType.HEADERS_FOOTERS,
                source=DetectionSource.RULE,
                confidence=self.rule_confidence,
                reason=f"Repeated page furniture on {len(pages)}/{document.page_count} pages",
                spans=spans,
                occurrences=occurrences,
            ))
        return findings

    def _detect_sensitive_furniture_parts(self, hits):
        """Detect project-control fragments without removing technical titles."""
        patterns = (
            (
            re.compile(
                r"^(?P<value>[A-Z][A-Za-z0-9&.,'-]*"
                r"(?:[ \t]+[A-Z][A-Za-z0-9&.,'-]*){0,7})[ \t]+"
                r"(?i:proj(?:ect)?\.?)[ \t]*(?i:number\b|no\b\.?|#)",
            ),
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            "Header/footer identity prefix attached to a project label",
            ),
            (
            re.compile(
                r"(?i:\bproj(?:ect)?\.?[ \t]+(?:name|title)[ \t]*[:=-][ \t]*)"
                r"(?P<value>[A-Za-z0-9][^\r\n|]{1,119})",
            ),
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            "Header/footer labeled project name or title",
            ),
            (
            re.compile(
                r"\b[A-Z][A-Z0-9&.-]{1,15}[ \t]+(?:Bldg\.?|Building)[ \t]+"
                r"(?:[A-Z](?![A-Za-z])|\d+[A-Z]?)(?:[ \t]*[-:][ \t]*"
                r"Level[ \t]+\d+[ \t]+TI)?\b",
                re.I,
            ),
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            "Header/footer building project identity",
            ),
            (
            re.compile(
                r"\b(?:project\s+)?rev(?:ision)?\b\.?\s*"
                r"(?:(?=[A-Za-z0-9./-]*\d)[A-Za-z0-9./-]+|"
                r"(?-i:[A-Z])(?![A-Za-z0-9]))"
                r"(?:\s+\d{1,4}[-/]\d{1,2}[-/]\d{2,4})?",
                re.I,
            ),
            EntityType.HEADER_FOOTER_REVISION_INFO,
            "Header/footer revision or issue information",
            ),
            (
            re.compile(
                r"\bDC\s*Type\s*F(?:.*?PRODUCT\s*DESIGN)?\b",
                re.I,
            ),
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            "Header/footer project or document identifier",
            ),
            (
            re.compile(r"\b(?:\d{4}\.[A-Z]\d|v\d+(?:\.\d+)+)\b", re.I),
            EntityType.TEMPLATE_VERSIONS,
            "Header/footer specification template version",
            ),
        )
        findings = []
        for _, text, line_spans in hits:
            line_spans = sorted(line_spans, key=lambda span: span.word_number)
            positions = []
            cursor = 0
            for span in line_spans:
                start = cursor
                end = start + len(span.text)
                positions.append((start, end, span))
                cursor = end + 1
            for pattern, entity_type, reason in patterns:
                for match in pattern.finditer(text):
                    value_group = "value" if "value" in pattern.groupindex else 0
                    start_char, end_char = match.span(value_group)
                    matched_spans = [
                        span for start, end, span in positions
                        if start < end_char and end > start_char
                    ]
                    if not matched_spans:
                        continue
                    findings.append(Finding(
                        entity_text=match.group(value_group).strip(),
                        entity_type=entity_type,
                        source=DetectionSource.RULE,
                        confidence=self.rule_confidence,
                        reason=reason,
                        spans=matched_spans,
                        occurrences=[matched_spans],
                    ))
        return findings

    @staticmethod
    def _in_margin_band(line_spans, page_height, frac=0.15):
        y0 = min(s.bbox[1] for s in line_spans)
        y1 = max(s.bbox[3] for s in line_spans)
        return y1 < page_height * frac or y0 > page_height * (1 - frac)

    def _detect_header_identifiers(self, document, furniture):
        """Find spaced/cased body variants of identifiers found in furniture."""
        tokens = {
            token for finding in furniture
            for token in re.findall(r"[A-Za-z0-9]+", finding.entity_text)
            if len(token) >= 4 and re.search(r"[a-z]", token)
            and re.search(r"[A-Z]", token[1:])
        }
        if not tokens:
            return []
        covered = {(span.page_number, span.start_char)
                   for finding in furniture for span in finding.spans}
        text = self._get_full_text(document)
        findings = []
        for token in sorted(tokens):
            pattern = re.compile(
                r"(?<![A-Za-z0-9])" +
                r"[\s\-_]*".join(map(re.escape, token)) +
                r"(?![A-Za-z0-9])", re.IGNORECASE)
            occurrences, first = [], None
            for match in pattern.finditer(text):
                group = self._find_spans_for_text_range(
                    document, match.start(), match.end())
                if group and not any(
                        (span.page_number, span.start_char) in covered
                        for span in group):
                    occurrences.append(group)
                    first = first or text[match.start():match.end()]
            if occurrences:
                findings.append(Finding(
                    entity_text=first,
                    entity_type=EntityType.PROJECT_NAME,
                    source=DetectionSource.RULE,
                    confidence=self.rule_confidence,
                    reason=f"Header identifier '{token}' found in body",
                    spans=[span for group in occurrences for span in group],
                    occurrences=occurrences,
                ))
        return findings

    def get_hints(self, document: 'Document') -> List[Dict[str, Any]]:
        """Return contextual keyword hints without treating them as entities."""
        full_text = self._get_full_text(document).lower()
        hints = []
        for pattern_info in self.compiled_patterns.get('keywords', []):
            for keyword in pattern_info['keywords']:
                if keyword in full_text:
                    hints.append({
                        'keyword': keyword,
                        'category': pattern_info['category'],
                        'subcategory': pattern_info.get('subcategory'),
                    })
        return hints

    def _detect_regex(self, document: 'Document') -> List[Finding]:
        """Detect entities using compiled regex patterns."""
        findings = []
        regex_patterns = self.compiled_patterns.get('regex', [])
        full_text = self._get_full_text(document)

        for pattern_info in regex_patterns:
            pattern_name = pattern_info['name']
            compiled_pattern = pattern_info['pattern']

            for match in compiled_pattern.finditer(full_text):
                value_group = "value" if "value" in compiled_pattern.groupindex else 0
                entity_text = match.group(value_group)
                if not entity_text.strip():
                    continue

                if pattern_name.startswith("date_") and not self._date_is_identifying(
                    document, match.start(), match.end()
                ):
                    continue

                percentage = pattern_name.startswith("dollar_") and bool(
                    re.fullmatch(r"\d+(?:\.\d+)?[ \t]*%", entity_text)
                )
                if percentage and not self._percentage_is_sensitive(
                    document, match.start(), match.end()
                ):
                    continue

                start_char, end_char = match.span(value_group)

                # Determine entity type based on pattern name
                entity_type = self._map_pattern_to_entity_type(pattern_name)

                if entity_type:
                    # Find which spans correspond to this match
                    matching_spans = self._find_spans_for_text_range(
                        document, start_char, end_char
                    )

                    if not matching_spans:
                        continue

                    finding = Finding(
                        entity_text=entity_text,
                        entity_type=entity_type,
                        source=DetectionSource.RULE,
                        confidence=self.rule_confidence,
                        reason=f"Detected by rule: {pattern_name}",
                        spans=matching_spans,
                        context_snippet=self._get_context_snippet(
                            document, start_char, end_char, 100
                        ),
                        evidence=(
                            {"financial_percentage": True, "route": "verify"}
                            if percentage else {}
                        ),
                    )
                    findings.append(finding)

        return findings

    def _percentage_is_sensitive(self, document, start: int, end: int) -> bool:
        text = self._get_line_text(document)
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if line_end < 0:
            line_end = len(text)
        return bool(re.search(
            r"\b(?:confidential|proprietary|negotiated|markup|profit|discount|"
            r"commission|ownership|equity|interest\s+rate|commercial\s+terms|"
            r"(?:contractor|consultant|design|management)\s+fees?)\b",
            text[line_start:line_end],
            re.I,
        ))

    def _date_is_identifying(self, document, start: int, end: int) -> bool:
        spans = self._find_spans_for_text_range(document, start, end)
        if any(span.zone in {"header", "footer"} for span in spans):
            return True
        text = self._get_line_text(document)
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if line_end < 0:
            line_end = len(text)
        context = text[line_start:line_end]
        return bool(re.search(
            r"\b(?:issued|issue|revision|rev\.?|dated|reissued|approved|"
            r"document\s+date|date\s+of\s+issue)\b",
            context,
            re.I,
        ))

    def _detect_keywords(self, document: 'Document') -> List[Finding]:
        """Detect entities using keyword matching."""
        findings = []
        keyword_patterns = self.compiled_patterns.get('keywords', [])
        full_text = self._get_full_text(document)
        full_text_lower = full_text.lower()

        for pattern_info in keyword_patterns:
            category = pattern_info['category']
            keywords = pattern_info['keywords']
            subcategory = pattern_info.get('subcategory')

            for keyword in keywords:
                if not keyword.strip():
                    continue

                # Find all occurrences of the keyword
                start = 0
                while True:
                    pos = full_text_lower.find(keyword, start)
                    if pos == -1:
                        break

                    # Check if it's a whole word match (simple boundary check)
                    before_char = full_text_lower[pos-1] if pos > 0 else ' '
                    after_char = full_text_lower[pos + len(keyword)] if pos + len(keyword) < len(full_text_lower) else ' '

                    # Simple word boundary: not alphanumeric
                    if not before_char.isalnum():
                        if not after_char.isalnum():
                            entity_text = self._get_original_text(document, pos, pos + len(keyword))

                            if not entity_text.strip():
                                start = pos + 1
                                continue

                            # Determine entity type based on category and subcategory
                            entity_type = self._map_keywords_to_entity_type(category, subcategory)

                            if entity_type:
                                # Find spans for this occurrence
                                matching_spans = self._find_spans_for_text_range(
                                    document, pos, pos + len(keyword)
                                )

                                if matching_spans:
                                    finding = Finding(
                                        entity_text=entity_text,
                                        entity_type=entity_type,
                                        source=DetectionSource.RULE,
                                        confidence=0.8,
                                        reason=f"Detected by keyword: {keyword} in category {category}",
                                        spans=matching_spans,
                                        context_snippet=self._get_context_snippet(
                                            document, pos, pos + len(keyword), 100
                                        )
                                    )
                                    findings.append(finding)

                    start = pos + 1

        return findings

    def _get_full_text(self, document: 'Document') -> str:
        """Get the full text of the document by reconstructing from spans."""
        if not hasattr(document, '_cached_full_text'):
            # Sort spans by start_char to reconstruct text in order
            sorted_spans = sorted(document.spans, key=lambda s: s.start_char)
            text_parts = []
            last_end = 0

            for span in sorted_spans:
                # Add any gap text (whitespace, etc.)
                if span.start_char > last_end:
                    text_parts.append(' ' * (span.start_char - last_end))
                text_parts.append(span.text)
                last_end = span.end_char

            document._cached_full_text = ''.join(text_parts)

        return document._cached_full_text

    def _get_line_text(self, document: 'Document') -> str:
        index = getattr(self, "_span_range_index", None)
        snapshot = getattr(self, "_line_text_snapshot", None)
        scoped = index is not None and index.source_spans is document.spans
        if scoped and snapshot is not None and snapshot[0] is document:
            return snapshot[1]
        text = preserve_line_boundaries(self._get_full_text(document), document.spans)
        if scoped:
            self._line_text_snapshot = (document, text)
        return text

    def _get_original_text(self, document: 'Document', start: int, end: int) -> str:
        """Extract original text for a character range."""
        full_text = self._get_full_text(document)
        return full_text[start:end]

    def _find_spans_for_text_range(
        self, document: 'Document', start_char: int, end_char: int
    ) -> List[Span]:
        """Find all spans that overlap with the given character range."""
        index = getattr(self, "_span_range_index", None)
        if index is not None and index.source_spans is document.spans:
            return index.find(start_char, end_char)
        matching_spans = []
        for span in document.spans:
            # Check for overlap: [span.start, span.end) intersects [start_char, end_char)
            if max(span.start_char, start_char) < min(span.end_char, end_char):
                matching_spans.append(span)
        return matching_spans

    def _get_context_snippet(
        self, document: 'Document', start_char: int, end_char: int, context_length: int
    ) -> str:
        """Get text snippet with context around the entity."""
        full_text = self._get_full_text(document)
        snippet_start = max(0, start_char - context_length)
        snippet_end = min(len(full_text), end_char + context_length)
        return full_text[snippet_start:snippet_end]

    def _map_pattern_to_entity_type(self, pattern_name: str) -> EntityType:
        """Map pattern names to entity types."""
        if pattern_name == 'email': return EntityType.EMAIL_ADDRESS
        if pattern_name == 'url': return EntityType.WEBSITE_URL
        if pattern_name == 'fax': return EntityType.FAX_NUMBER
        if pattern_name.startswith('phone_'): return EntityType.PHONE_NUMBER
        if pattern_name.startswith('permit_'): return EntityType.PERMIT_NUMBER
        if pattern_name.startswith('pe_'): return EntityType.PE_RA_STAMP
        if pattern_name.startswith('project_'): return EntityType.PROJECT_NUMBER
        if pattern_name.startswith('contract_'): return EntityType.CONTRACT_NUMBER
        if pattern_name.startswith('address_'): return EntityType.MAILING_ADDRESS
        if pattern_name.startswith('dollar_'): return EntityType.DOLLAR_AMOUNTS
        if pattern_name.startswith('date_'): return EntityType.REVISION_DATES
        return None

    def _map_keywords_to_entity_type(
        self, category: str, subcategory: Optional[str]
    ) -> Optional[EntityType]:
        """Map keyword categories to entity types."""
        if category == 'entity_keywords':
            subcategory_mapping = {
                'owner_client': EntityType.OWNER_CLIENT_NAME,
                'architect': EntityType.ARCHITECT_FIRM_NAME,
                'engineer': EntityType.ENGINEER_FIRM_NAME,
                'consultant': EntityType.CONSULTANT_FIRM_NAME,
                'cm_gc': EntityType.CM_GC_FIRM_NAME,
                'commissioning_agent': EntityType.COMMISSIONING_AGENT_NAME,
                'project_manager': EntityType.PROJECT_MANAGER_NAME,
                'architect_of_record': EntityType.ARCHITECT_OF_RECORD_NAME,
                'spec_writer': EntityType.SPEC_WRITER_NAME,
                'reviewer': EntityType.REVIEWER_NAME
            }
            return subcategory_mapping.get(subcategory)
        if category == 'security_keywords': return EntityType.DIVISION_28_CONTENT
        if category == 'basis_of_design_indicators': return EntityType.BASIS_OF_DESIGN
        if category == 'client_standards_indicators': return EntityType.CLIENT_SPECIFIC_STANDARDS
        if category == 'site_specific_indicators': return EntityType.SITE_SPECIFICS_TECHNICAL
        if category == 'header_footer_indicators': return EntityType.HEADERS_FOOTERS
        if category == 'watermark_indicators': return EntityType.WATERMARKS
        if category == 'revision_indicators': return EntityType.REVISION_ISSUE_BLOCKS
        return None