"""Propagate document-profile aliases to every word-level occurrence."""
import re
from typing import Dict, List

from ..models.document import Document, Span, SpanRangeIndex
from ..models.finding import Finding
from ..models.enums import DetectionSource, EntityType
from ..llm.hardening import COMPANY_TYPES, is_generic_party_phrase
from .identity import alias_key
from .supplier_candidates import is_generic_supplier_candidate


class AliasPropagator:
    """Find all profile aliases, including header/footer and PDF spacing variants."""

    def propagate(self, document: Document, profile: Dict) -> List[Finding]:
        text, spans = self._full_text(document)
        index = SpanRangeIndex(spans, strict_ranges=False)
        entities = [entity for entity in profile.get("entities", []) if isinstance(entity, dict)]
        organization_types = COMPANY_TYPES - {"basis_of_design"}
        canonical_classes = {}
        alias_owners = {}
        for entity in entities:
            canonical = entity.get("canonical", "")
            if not isinstance(canonical, str) or not canonical.strip():
                continue
            entity_type = entity.get("entity_type")
            identity_class = "organization" if entity_type in organization_types else entity_type
            canonical_key = alias_key(canonical)
            canonical_classes.setdefault(canonical_key, set()).add(identity_class)
            aliases = entity.get("aliases", [])
            for alias in aliases if isinstance(aliases, list) else []:
                if isinstance(alias, str) and alias_key(alias) != canonical_key:
                    alias_owners.setdefault(alias_key(alias), set()).add((canonical_key, identity_class))
        findings = []
        patterns = {}
        for entity in entities:
            entity_type = self._entity_type(entity.get("entity_type"))
            if entity_type is None:
                continue
            canonical = entity.get("canonical", "")
            if (not isinstance(canonical, str) or is_generic_party_phrase(canonical)
                    or entity_type.value in COMPANY_TYPES and is_generic_supplier_candidate(canonical)):
                continue
            identity_class = "organization" if entity_type.value in organization_types else entity_type.value
            entity_aliases = entity.get("aliases", [])
            aliases = list(dict.fromkeys(
                [canonical] + (entity_aliases if isinstance(entity_aliases, list) else [])
            ))
            seen_aliases = set()
            for alias in aliases:
                if not isinstance(alias, str) or len(alias.strip()) < 3:
                    continue
                key = alias.casefold()
                if key in seen_aliases:
                    continue
                seen_aliases.add(key)
                if alias != canonical and (
                    is_generic_party_phrase(alias)
                    or len(alias_owners.get(alias_key(alias), set())) > 1
                    or canonical_classes.get(alias_key(alias), {identity_class}) != {identity_class}
                ):
                    continue
                if key not in patterns:
                    patterns[key] = self._alias_pattern(alias)
                pattern = patterns[key]
                entity_id = entity.get("id")
                if entity_type == EntityType.BASIS_OF_DESIGN and str(entity_id).startswith("org_"):
                    entity_id = None
                for match in pattern.finditer(text):
                    occurrence = index.find(match.start(), match.end())
                    if not occurrence:
                        continue
                    findings.append(Finding(
                        entity_text=alias,
                        entity_type=entity_type,
                        source=DetectionSource.RULE,
                        confidence=0.99,
                        reason="Profile alias propagated across the full document",
                        spans=occurrence,
                        occurrences=[occurrence],
                        entity_id=entity_id,
                        evidence={
                            "profile_alias": True, "profile_canonical": canonical,
                            "matched_alias": alias, "matched_text": match.group(),
                        },
                    ))
        return self._dedupe(findings)

    @staticmethod
    def _alias_pattern(alias: str) -> re.Pattern:
        parts = [
            re.escape(part).replace(re.escape("&"), r"\s*&\s*")
            for part in alias.split()
        ]
        return re.compile(
            r"(?<![A-Za-z0-9])" + r"[\s\-_\u2010-\u2015]+".join(parts) +
            r"(?![A-Za-z0-9])", re.IGNORECASE
        )

    @staticmethod
    def _entity_type(value):
        try:
            return EntityType(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _full_text(document: Document):
        spans = sorted(document.spans, key=lambda item: item.start_char)
        parts = []
        previous = None
        for span in spans:
            if previous is not None:
                parts.append(
                    "\n" if (span.block_number, span.line_number) !=
                    (previous.block_number, previous.line_number) else " "
                )
            parts.append(span.text)
            previous = span
        return "".join(parts), spans

    @staticmethod
    def _dedupe(findings: List[Finding]) -> List[Finding]:
        seen = set()
        result = []
        for finding in findings:
            key = (
                finding.entity_id, finding.entity_type, finding.entity_text.casefold(),
                tuple((span.page_number, span.start_char, span.end_char)
                      for span in finding.spans),
            )
            if key not in seen:
                seen.add(key)
                result.append(finding)
        return result
