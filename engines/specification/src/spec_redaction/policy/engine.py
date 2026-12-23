"""
Policy engine that combines detector outputs and applies rules-win logic.
"""
from typing import List, Dict, Any, Optional
from ..models.finding import Finding, DetectionSource, EntityType
from ..models.cluster import EntityCluster, ActionType, DecisionMaker
from ..models.document import Document, Span, ZoneType
from ..models.enums import more_protective_action
from ..llm.hardening import is_generic_role_label
from ..detection.supplier_candidates import generic_technical_locations, preserve_line_boundaries
from bisect import bisect_left
import re
import yaml
import logging

logger = logging.getLogger(__name__)
REFERENCE_NUMBER = (
    r"(?:\d{2}[ \t]+\d{2}[ \t]+\d{2}(?:\.\d+)?|"
    r"(?:[A-Z]{1,3}[ \t]*-?[ \t]*)?\d[A-Z0-9]*"
    r"(?:[./:_-](?:[A-Z]{1,3}[ \t]+)?[A-Z0-9]+)*)"
)
REFERENCE_LABEL = (
    r"(?:(?:Standards?|Std\.?|Sections?|Secs?\.?|Figures?|Figs?\.?|Tables?|"
    r"Chapters?|Clauses?|Nos?\.?)\s+)*"
)
REFERENCE_SEQUENCE = (
    REFERENCE_NUMBER
    + r"(?:\s*(?:,|;|&|\band\b|\bor\b|\bthrough\b|\bto\b)\s*"
    + REFERENCE_LABEL
    + r"(?!\d+[.)]\s+" + REFERENCE_LABEL + REFERENCE_NUMBER + r")"
    + REFERENCE_NUMBER + r")*(?![\w@])"
)
DRAWING_INDEX_NUMBER = r"[A-Z]{1,3}[-.]?\d{1,3}(?:[.-]\d{1,3})*[A-Z]?"
DRAWING_INDEX_ROW = re.compile(r"[ \t]*" + DRAWING_INDEX_NUMBER + r"(?:[ \t]+[^\n]*)?", re.I)
STANDARD_PATTERN = re.compile(
    r"\b(?:ASTM|ISTM|ANSI(?:/(?:BHMA|ASME))?|UL|FM|NFPA|ASHRAE|CDPH|ASME|ASSE|"
    r"ACI|AISC|AAMA|AWS|NEMA|SSPC|AMCA|AASHTO|ISO(?:/IEC)?|IEC|CSA|"
    r"CBC|IBC|IRC|IECC|IMC|IPC|IFC|ICC(?:-ES)?|ADAAG|ADA|DIN|EN|BS(?:[ \t]+EN)?|"
    r"California[ \t]+Building[ \t]+Code|International[ \t]+Building[ \t]+Code)\s+"
    + REFERENCE_LABEL + REFERENCE_SEQUENCE
    + r"|\b(?:Drawings?|Dwgs?\.?|Details?|Figures?|Figs?\.?|Tables?|Sheets?|Sections?|Secs?\.?)\s+"
    + r"(?:(?:Nos?\.?|#)\s*)?" + REFERENCE_SEQUENCE
    + r"|(?P<drawing_index_heading>^[ \t]*(?:DRAWING|SHEET)[ \t]+(?:INDEX|INDICES|INDEXES)[ \t]*$)"
    + r"|(?P<drawing_index_entry>^[ \t]*" + DRAWING_INDEX_NUMBER
    + r"(?=[ \t]+[A-Z]|[ \t]*$))", re.I | re.M
)


def standard_reference_matches(text):
    index_start = None
    for match in STANDARD_PATTERN.finditer(text):
        if match.lastgroup == "drawing_index_heading":
            index_start = match.end()
        elif match.lastgroup == "drawing_index_entry":
            if index_start is None:
                continue
            previous_rows = text[index_start:match.start()]
            if len(previous_rows) > 4000 or any(
                line.strip() and not DRAWING_INDEX_ROW.fullmatch(line)
                for line in previous_rows.splitlines()
            ):
                index_start = None
                continue
        yield match


class PolicyEngine:
    """Applies policy rules and combines outputs from multiple detectors."""

    def __init__(self, policy_path: str = "configs/policy.yaml",
                 rules_path: str = "configs/rules.yaml",
                 settings_path: str = "configs/settings.yaml"):
        """
        Initialize the policy engine.

        Args:
            policy_path: Path to policy YAML
            rules_path: Path to rules YAML
            settings_path: Path to settings YAML
        """
        self.policy_config = self._load_yaml(policy_path)
        self.rules_config = self._load_yaml(rules_path)
        self.settings_config = self._load_yaml(settings_path)
        self.entity_type_actions = self._build_entity_action_map()
        logger.info("PolicyEngine initialized")

    def _load_yaml(self, path: str) -> Dict[str, Any]:
        """Load YAML configuration file."""
        try:
            with open(path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Configuration file not found: {path}")
            return {}
        except Exception as e:
            logger.error(f"Error loading configuration {path}: {e}")
            return {}

    def _build_entity_action_map(self) -> Dict[EntityType, ActionType]:
        """Build a mapping from entity types to their default actions."""
        action_map = {}
        entity_types = self.policy_config.get('entity_types', {})

        for entity_type_str, config in entity_types.items():
            try:
                entity_type = EntityType(entity_type_str)
                action_str = config.get('action', 'keep')
                action_map[entity_type] = ActionType(action_str)
            except ValueError as e:
                logger.warning(f"Unknown entity type in policy: {entity_type_str}")
            except Exception as e:
                logger.warning(f"Error mapping entity type {entity_type_str}: {e}")

        return action_map

    def combine_detections(self, rule_findings: List[Finding],
                          llm_findings: List[Finding]) -> List[Finding]:
        """
        Combine findings from rule and LLM detectors, applying rules-win logic.

        Args:
            rule_findings: Findings from rule detector
            llm_findings: Findings from LLM detector

        Returns:
            Combined list of findings
        """
        # Start with all rule findings (they have higher priority)
        combined = list(rule_findings)

        # Only high-precision rules suppress an overlapping LLM result. A
        # contextual rule hit must not hide an LLM keep decision.
        high_precision_types = {
            EntityType.EMAIL_ADDRESS, EntityType.PHONE_NUMBER,
            EntityType.FAX_NUMBER, EntityType.WEBSITE_URL,
        }
        rule_entity_texts = {
            f.entity_text.lower() for f in rule_findings
            if f.entity_type in high_precision_types
        }

        # Add LLM findings that don't conflict with rule findings
        for llm_finding in llm_findings:
            # Check if this exact text was already found by rules
            if llm_finding.entity_text.lower() not in rule_entity_texts:
                combined.append(llm_finding)
            else:
                # Conflict: rule finding takes precedence
                # We could log this for analysis
                logger.debug(f"Rule-based finding overrides LLM for: {llm_finding.entity_text}")

        combined = [
            finding for finding in combined
            if not is_generic_role_label(finding.entity_text)
        ]
        human_keeps = [
            finding for finding in combined
            if finding.learned_action == ActionType.KEEP
            and finding.evidence.get("lexicon")
            and finding.evidence.get("lexicon_source") == "human"
            and not any(span.image_kind is not None for span in finding.spans)
        ]
        if human_keeps:
            protected = {
                (span.page_number, span.start_char, span.end_char)
                for finding in human_keeps for span in finding.spans
            }
            human_keep_ids = {id(finding) for finding in human_keeps}
            preserved = []
            for finding in combined:
                if id(finding) in human_keep_ids or any(
                    span.image_kind is not None for span in finding.spans
                ):
                    preserved.append(finding)
                else:
                    preserved.extend(self._preserve_protected_spans([finding], protected))
            combined = preserved
        logger.info(f"Combined {len(rule_findings)} rule findings and {len(llm_findings)} LLM findings into {len(combined)} total findings")
        return combined

    @staticmethod
    def preserve_standard_references(findings, full_text, source_spans):
        ordered = sorted(source_spans, key=lambda span: span.start_char)
        starts = [span.start_char for span in ordered]
        protected = set()
        standards = []
        reference_text = preserve_line_boundaries(full_text, source_spans)
        for match in standard_reference_matches(reference_text):
            start = max(0, bisect_left(starts, match.start()) - 1)
            occurrence = []
            for position in range(start, len(ordered)):
                span = ordered[position]
                if span.start_char >= match.end():
                    break
                if span.end_char > match.start():
                    occurrence.append(span)
                    protected.add((span.page_number, span.start_char, span.end_char))
            if occurrence:
                standards.append(Finding(
                    entity_text=match.group(), entity_type=EntityType.ASTM_ANSI_REFERENCES,
                    source=DetectionSource.RULE, confidence=1.0,
                    reason='Preserve technical standard reference',
                    spans=occurrence, occurrences=[occurrence],
                    learned_action=ActionType.KEEP, rule_auto_eligible=True,
                ))
        if not protected:
            return findings
        return PolicyEngine._preserve_protected_spans(findings, protected) + standards

    @staticmethod
    def preserve_generic_technical_usage(findings, document: Document):
        protected = generic_technical_locations(document, findings)
        if not protected:
            return findings
        preserved = PolicyEngine._preserve_protected_spans(findings, protected)
        words = [span for span in document.spans
                 if (span.page_number, span.start_char, span.end_char) in protected]
        preserved.extend(Finding(
            entity_text=span.text, entity_type=EntityType.EXECUTION_REQUIREMENTS,
            source=DetectionSource.RULE, confidence=1.0, learned_action=ActionType.KEEP,
            spans=[span], occurrences=[[span]], rule_auto_eligible=True,
            reason="Ordinary technical usage in specification context",
            evidence={"protected_generic_usage": True},
        ) for span in words)
        return preserved

    @staticmethod
    def preserve_form_labels(findings, document: Document):
        label_pattern = re.compile(
            r"\b(?:RFI\s+(?:Number|No\.?)|E[-\u2010-\u2015]?Mail\s+Address)(?!\w)\s*:?,?",
            re.I,
        )
        ordered = sorted(document.spans, key=lambda span: span.start_char)
        starts = [span.start_char for span in ordered]
        parts = []
        previous_end = 0
        for span in ordered:
            if span.start_char > previous_end:
                parts.append(" " * (span.start_char - previous_end))
            parts.append(span.text)
            previous_end = span.end_char
        protected = set()
        for match in label_pattern.finditer("".join(parts)):
            for span in ordered[max(0, bisect_left(starts, match.start()) - 1):]:
                if span.start_char >= match.end():
                    break
                if span.end_char > match.start():
                    protected.add((span.page_number, span.start_char, span.end_char))
        return PolicyEngine._preserve_protected_spans(findings, protected)

    @staticmethod
    def preserve_masterformat_headings(findings, document: Document):
        from ..detection.supplier_candidates import generic_specification_title_locations, candidate_matches

        heading_pattern = re.compile(
            r"^[ \t]*(?:DIVISION[ \t]+(?:0\d|[1-4]\d)\b|"
            r"SECTION[ \t]+(?:\d{2}[ \t]*){3}\b|"
            r"SECTION[ \t]+[0-4]\d{5}\b|"
            r"[0-4]\d{5}[ \t]+[A-Z]|"
            r"PART[ \t]+[123]\b)",
            re.I,
        )
        lines = {}
        for span in document.spans:
            key = (span.page_number, span.block_number, span.line_number)
            lines.setdefault(key, []).append(span)
        protected = {
            (span.page_number, span.start_char, span.end_char)
            for spans in lines.values()
            if heading_pattern.match(" ".join(
                item.text for item in sorted(spans, key=lambda item: item.word_number)
            ))
            for span in spans
        }
        technical_types = {
            EntityType.MASTERFORMAT_STRUCTURE, EntityType.MATERIALS_PRODUCTS,
            EntityType.EXECUTION_REQUIREMENTS, EntityType.GENERIC_SUBMITTALS,
            EntityType.CODE_STANDARDS, EntityType.DEFINITIONS_ABBREVIATIONS,
            EntityType.ROLE_REFERENCES, EntityType.GENERIC_MANUFACTURERS,
            EntityType.ASTM_ANSI_REFERENCES,
        }
        title_types = technical_types | {EntityType.NAMED_SUPPLIER}
        preserved = PolicyEngine._preserve_protected_spans(findings, protected, title_types)
        title_locations = generic_specification_title_locations(document)
        for finding in preserved:
            if (
                finding.evidence.get("lexicon_source") == "human" or finding.entity_type not in title_types
                or (finding.llm_action == ActionType.FLAG and candidate_matches(finding.entity_text))
            ):
                title_locations.difference_update(
                    (span.page_number, span.start_char, span.end_char) for span in finding.spans
                )
        return PolicyEngine._preserve_protected_spans(preserved, title_locations, title_types)

    @staticmethod
    def _preserve_protected_spans(findings, protected, eligible_types=None):
        from ..detection.supplier_candidates import candidate_matches
        preserved = []
        for finding in findings:
            if eligible_types is not None and finding.entity_type not in eligible_types:
                preserved.append(finding)
                continue
            if finding.evidence.get("lexicon_source") == "human" or (
                finding.entity_type == EntityType.NAMED_SUPPLIER and candidate_matches(finding.entity_text)
            ):
                preserved.append(finding)
                continue
            if not any((span.page_number, span.start_char, span.end_char) in protected for span in finding.spans):
                preserved.append(finding)
                continue
            groups = []
            previous = None
            for span in sorted(finding.spans, key=lambda item: item.start_char):
                if (span.page_number, span.start_char, span.end_char) in protected:
                    previous = None
                    continue
                if previous is None or (
                    span.page_number, span.block_number, span.line_number, span.word_number
                ) != (
                    previous.page_number, previous.block_number, previous.line_number, previous.word_number + 1
                ):
                    groups.append([])
                groups[-1].append(span)
                previous = span
            for group in groups:
                preserved.append(finding.model_copy(update={
                    'entity_text': ' '.join(span.text for span in group),
                    'spans': group, 'occurrences': [group],
                }))
        return preserved

    @staticmethod
    def preserve_index_dates(findings, document: Document):
        index_heading = re.compile(
            r"(?:TABLE\s+OF\s+CONTENTS|INDEX\s+OF\s+"
            r"(?:ISSUES|DISCIPLINES|SECTIONS|SPECIFICATIONS|DRAWINGS)|"
            r"SPECIFICATIONS?\s+INDEX)(?:\s+\(?CONTINUED\)?)?\s*:?",
            re.I,
        )
        lines = {}
        for span in document.spans:
            key = (span.page_number, span.block_number, span.line_number)
            lines.setdefault(key, []).append(span)
        index_pages = {
            page for (page, _, _), spans in lines.items()
            if page != 1 and index_heading.fullmatch(
                " ".join(span.text for span in sorted(spans, key=lambda item: item.word_number))
            )
        }
        if not index_pages:
            return findings

        protected = set()
        for span in document.spans:
            if span.page_number not in index_pages or span.zone in {
                ZoneType.HEADER, ZoneType.FOOTER,
            }:
                continue
            if span.zone == ZoneType.UNKNOWN and document.page_heights:
                height = document.page_heights[span.page_number - 1]
                if span.bbox[1] < height * 0.1 or span.bbox[3] > height * 0.9:
                    continue
            protected.add((span.page_number, span.start_char, span.end_char))

        preserved = []
        date_types = {EntityType.DATES_IDENTIFYING, EntityType.REVISION_DATES}
        for finding in findings:
            is_date = finding.entity_type in date_types or (
                finding.entity_type == EntityType.HEADER_FOOTER_REVISION_INFO
                and re.search(
                    r"\b(?:19|20)\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
                    finding.entity_text,
                )
            )
            if not is_date:
                preserved.append(finding)
                continue
            occurrences = [
                [span for span in occurrence
                 if (span.page_number, span.start_char, span.end_char) not in protected]
                for occurrence in (finding.occurrences or [finding.spans])
            ]
            occurrences = [occurrence for occurrence in occurrences if occurrence]
            if occurrences:
                preserved.append(finding.model_copy(update={
                    'spans': [span for occurrence in occurrences for span in occurrence],
                    'occurrences': occurrences,
                }))
        return preserved

    def get_default_action(self, entity_type) -> ActionType:
        """
        Get the default action for an entity type according to policy.

        Args:
            entity_type: The entity type (EntityType enum or string)

        Returns:
            ActionType enum
        """
        # Handle both enum and string (due to use_enum_values=True in Finding model)
        if hasattr(entity_type, 'value'):
            entity_type_key = entity_type
        else:
            # It's a string, convert to enum
            try:
                entity_type_key = EntityType(entity_type)
            except ValueError:
                return ActionType.KEEP

        return self.entity_type_actions.get(entity_type_key, ActionType.KEEP)

    def apply_rules_win(self, findings: List[Finding]) -> List[Finding]:
        """
        Apply rules-win logic: if a rule detector found something, it overrides LLM.

        Args:
            findings: List of findings (should already be combined)

        Returns:
            Findings with appropriate confidence and source indicators
        """
        # In our current implementation, we already handled this in combine_detections
        # But we can add metadata to indicate if a finding was overridden
        for finding in findings:
            # We could add a field to indicate if this was rule-confirmed
            pass
        return findings

    def get_action_for_finding(self, finding: Finding) -> ActionType:
        """
        Get the recommended action for a finding based on policy and detection source.

        Args:
            finding: The finding to evaluate

        Returns:
            ActionType enum
        """
        if finding.learned_action:
            try:
                return ActionType(finding.learned_action)
            except ValueError:
                logger.warning("Ignoring invalid learned action on %s", finding.entity_text)
        policy_action = self.get_default_action(finding.entity_type)
        if not finding.llm_action:
            return policy_action
        return self.more_protective_action(policy_action, ActionType(finding.llm_action))

    @staticmethod
    def more_protective_action(
        policy_action: ActionType, llm_action: Optional[ActionType]
    ) -> ActionType:
        """Use the shared rank for concrete actions; preserve unresolved FLAG."""
        if llm_action is None:
            return policy_action
        if policy_action == ActionType.FLAG or llm_action == ActionType.FLAG:
            return ActionType.FLAG
        return more_protective_action(policy_action, llm_action)

    def should_auto_apply(self, finding: Finding) -> bool:
        """
        Determine if a finding should be auto-applied based on confidence and thresholds.

        Args:
            finding: The finding to evaluate

        Returns:
            True if should auto-apply
        """
        settings = self.settings_config.get('detection', {})
        threshold = settings.get('confidence_threshold_auto_apply', 0.9)

        # Rule-based findings have inherent high confidence
        if finding.source == DetectionSource.RULE:
            return finding.confidence >= threshold

        # LLM findings need to meet the threshold
        return finding.confidence >= threshold

    def needs_human_review(self, finding: Finding) -> bool:
        """
        Determine if a finding needs human review.

        Args:
            finding: The finding to evaluate

        Returns:
            True if needs human review
        """
        # Check if entity type is configured to always need human review
        safety_config = self.settings_config.get('safety', {})
        always_review = safety_config.get('require_human_override_for', [])

        # Handle both enum and string (due to use_enum_values=True in Finding model)
        entity_type_value = finding.entity_type.value if hasattr(finding.entity_type, 'value') else finding.entity_type

        if entity_type_value in always_review:
            return True

        # Check confidence thresholds
        settings = self.settings_config.get('detection', {})
        auto_threshold = settings.get('confidence_threshold_auto_apply', 0.9)
        quick_threshold = settings.get('confidence_threshold_quick_confirm', 0.7)

        # Below quick threshold definitely needs review
        if finding.confidence < quick_threshold:
            return True

        # Between quick and auto threshold might go to quick-confirm queue
        # Above auto threshold can be auto-applied
        return finding.confidence < auto_threshold

    def get_review_tier(self, finding: Finding) -> str:
        """
        Get the review tier for a finding.

        Args:
            finding: The finding to evaluate

        Returns:
            Review tier: 'auto', 'quick-confirm', or 'review'
        """
        if self.should_auto_apply(finding):
            return 'auto'
        elif self.needs_human_review(finding):
            return 'review'
        else:
            return 'quick-confirm'


def load_configs() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Load all configuration files.

    Returns:
        Tuple of (policy_config, rules_config, settings_config)
    """
    engine = PolicyEngine()
    return engine.policy_config, engine.rules_config, engine.settings_config