"""
Entity clustering module to group similar entities and prepare for review.
"""
from typing import List, Dict, Any, Tuple
from difflib import SequenceMatcher
import hashlib
import json
from ..models.finding import Finding, EntityType
from ..models.cluster import EntityCluster, ActionType, DecisionMaker
from ..models.enums import PROTECTION_RANK
import logging
from ..detection.identity import alias_key, is_company_type

logger = logging.getLogger(__name__)


class EntityClusterer:
    """Groups similar entity findings into clusters for efficient review."""

    def __init__(self, similarity_threshold: float = 0.85):
        """
        Initialize the clusterer.

        Args:
            similarity_threshold: Threshold for considering strings similar (0.0-1.0)
        """
        self.similarity_threshold = similarity_threshold
        logger.info(f"EntityClusterer initialized with similarity threshold {similarity_threshold}")

    def cluster_findings(self, findings: List[Finding]) -> List[EntityCluster]:
        """
        Group findings into clusters of similar entities.

        Args:
            findings: List of Finding objects to cluster

        Returns:
            List of EntityCluster objects
        """
        if not findings:
            return []

        clusters = []
        text_findings = []
        for finding in findings:
            if any(span.image_kind is not None for span in finding.spans):
                clusters.append(self._create_cluster_from_findings([finding], finding.entity_type))
            else:
                text_findings.append(finding)
        findings_by_type = self._group_by_entity_type(text_findings)

        # Cluster within each entity type
        for entity_type, type_findings in findings_by_type.items():
            type_clusters = self._cluster_similar_strings(type_findings, entity_type)
            clusters.extend(type_clusters)

        logger.info(f"Clustered {len(findings)} findings into {len(clusters)} clusters")
        return clusters

    def _group_by_entity_type(self, findings: List[Finding]) -> Dict[EntityType, List[Finding]]:
        """Group findings by their entity type."""
        groups = {}
        for finding in findings:
            if finding.entity_type not in groups:
                groups[finding.entity_type] = []
            groups[finding.entity_type].append(finding)
        return groups

    def _cluster_similar_strings(self, findings: List[Finding],
                               entity_type: EntityType) -> List[EntityCluster]:
        """
        Cluster findings of the same entity type by string similarity.

        Args:
            findings: List of findings of the same entity type
            entity_type: The entity type for these findings

        Returns:
            List of clusters for this entity type
        """
        if not findings:
            return []

        # Sort findings by entity text for deterministic processing
        sorted_findings = sorted(findings, key=lambda f: f.entity_text.lower())

        clusters = []
        used_findings = set()

        for i, finding in enumerate(sorted_findings):
            if i in used_findings:
                continue

            # Start a new cluster with this finding
            cluster_findings = [finding]
            used_findings.add(i)

            # Look for similar findings to add to this cluster
            for j in range(i + 1, len(sorted_findings)):
                if j in used_findings:
                    continue

                other_finding = sorted_findings[j]

                shared_entity_id = (
                    finding.entity_id and other_finding.entity_id
                    and finding.entity_id == other_finding.entity_id
                )
                if is_company_type(entity_type):
                    left_key = alias_key(finding.entity_text)
                    right_key = alias_key(other_finding.entity_text)
                    left_canonical = finding.evidence.get("profile_canonical") or finding.evidence.get("lexicon_canonical")
                    right_canonical = other_finding.evidence.get("profile_canonical") or other_finding.evidence.get("lexicon_canonical")
                    identity_conflict = bool(left_canonical and right_canonical
                                             and alias_key(left_canonical) != alias_key(right_canonical))
                    same_entity = bool(
                        left_key
                        and left_key == right_key
                        or shared_entity_id
                        and str(finding.entity_id).startswith("org_")
                    ) and not identity_conflict
                    can_fuzzy_merge = False
                else:
                    similarity = self._calculate_similarity(finding.entity_text, other_finding.entity_text)
                    same_entity = bool(shared_entity_id)
                    contained = (
                        finding.entity_text.casefold()
                        in other_finding.entity_text.casefold()
                        or other_finding.entity_text.casefold()
                        in finding.entity_text.casefold()
                    )
                    can_fuzzy_merge = self._can_fuzzy_merge(
                        entity_type, finding.entity_text, other_finding.entity_text
                    ) and (similarity >= self.similarity_threshold or contained)

                if same_entity or can_fuzzy_merge:
                    cluster_findings.append(other_finding)
                    used_findings.add(j)

            # Create cluster from the grouped findings
            cluster = self._create_cluster_from_findings(cluster_findings, entity_type)
            clusters.append(cluster)

        return clusters

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate similarity between two strings using SequenceMatcher.

        Args:
            text1: First string
            text2: Second string

        Returns:
            Similarity score between 0.0 and 1.0
        """
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def _create_cluster_from_findings(self, findings: List[Finding],
                                    entity_type: EntityType) -> EntityCluster:
        """
        Create an EntityCluster from a list of findings.

        Args:
            findings: List of findings to include in the cluster
            entity_type: Entity type for the cluster

        Returns:
            EntityCluster object
        """
        # Collect all variants
        variants = list(set(f.entity_text for f in findings))
        variants.sort()  # For deterministic ordering

        # Determine canonical form (usually the most frequent or first)
        # For simplicity, we'll use the first variant
        canonical_text = variants[0] if variants else ""
        verified_canonicals = {
            value for finding in findings
            for value in [finding.evidence.get("profile_canonical"), finding.evidence.get("lexicon_canonical")]
            if value in variants
        }
        if verified_canonicals:
            canonical_text = max(verified_canonicals, key=lambda value: (len(value), value.casefold()))

        all_spans = []
        all_occurrences = []
        all_pages = set()
        sources = set()
        action_conflict = False
        llm_actions = []
        policy_actions = []
        llm_confidences = []
        llm_bases = []
        llm_reasons = []
        learned_actions = []
        rule_auto_eligible = False

        for finding in findings:
            all_spans.extend(finding.spans)
            all_occurrences.extend(finding.occurrences or self._fallback_occurrences(finding.spans))
            sources.add(finding.source)
            action_conflict = action_conflict or finding.action_conflict
            if finding.llm_action:
                llm_actions.append(finding.llm_action)
            if finding.policy_action:
                policy_actions.append(finding.policy_action)
            if finding.llm_confidence:
                llm_confidences.append(finding.llm_confidence)
            if finding.learned_action:
                learned_actions.append(finding.learned_action)
            rule_auto_eligible = rule_auto_eligible or finding.rule_auto_eligible
            if finding.decision_basis:
                llm_bases.append(finding.decision_basis)
            source_value = (
                finding.source.value
                if hasattr(finding.source, "value")
                else finding.source
            )
            if finding.reason and source_value == "llm":
                llm_reasons.append(finding.reason)
            for span in finding.spans:
                all_pages.add(span.page_number)
        all_spans = self._dedupe_spans(all_spans)

        # Determine proposed action based on findings
        # We'll use the highest confidence recommendation, or aggregate
        proposed_action, confidence, reason = self._aggregate_proposed_action(findings)

        unique_occurrences = self._dedupe_occurrences(all_occurrences)
        identity = canonical_text
        if any(span.image_kind is not None for span in all_spans):
            identity += json.dumps([(span.page_number, span.image_kind,
                                     [round(value, 3) for value in (span.image_bbox or span.bbox)])
                                    for span in all_spans], sort_keys=True)
        cluster = EntityCluster(
            canonical_text=canonical_text,
            variants=variants,
            entity_type=entity_type,
            entity_id=next(
                (finding.entity_id for finding in findings if finding.entity_id),
                None,
            ),
            cluster_id=self._cluster_id(entity_type, identity),
            total_occurrences=len(unique_occurrences),
            pages=sorted(list(all_pages)),
            proposed_action=proposed_action,
            proposed_by=DecisionMaker.AUTO,  # Will be updated if human overrides
            confidence=confidence,
            reason=reason,
            spans=all_spans,
            occurrences=unique_occurrences,
            sources=list(sources),
            action_conflict=action_conflict,
            classification_uncertain=any(
                finding.evidence.get("classification_rejected")
                or finding.evidence.get("llm_verdict") == "uncertain"
                for finding in findings
            ),
            llm_action=llm_actions[0] if llm_actions else None,
            policy_action=policy_actions[0] if policy_actions else None,
            llm_confidence=llm_confidences[0] if llm_confidences else None,
            llm_basis=llm_bases[0] if llm_bases else None,
            llm_reason="; ".join(dict.fromkeys(llm_reasons)) or None,
            learned_action=learned_actions[0] if learned_actions else None,
            rule_auto_eligible=rule_auto_eligible,
            context_snippets=list(set(f.context_snippet for f in findings if f.context_snippet))
        )

        return cluster

    def _aggregate_proposed_action(self, findings: List[Finding]) -> Tuple[ActionType, float, str]:
        """
        Aggregate proposed actions from multiple findings into a single cluster action.

        Args:
            findings: List of findings with proposed actions

        Returns:
            Tuple of (action, confidence, reason)
        """
        total_confidence = 0.0
        reasons = []
        actions = []

        for finding in findings:
            action = finding.recommended_action or ActionType.FLAG
            actions.append(action)
            total_confidence += finding.confidence
            if finding.reason:
                reasons.append(finding.reason)

        # A cluster must not become less protective because a less-sensitive
        # finding happens to occur more often than a conflicting finding.
        proposed_action = (
            ActionType.FLAG
            if ActionType.FLAG in actions
            else max(actions, key=PROTECTION_RANK.__getitem__)
            if actions
            else ActionType.FLAG
        )

        # Average confidence
        avg_confidence = total_confidence / len(findings) if findings else 0.5

        # Combine reasons
        combined_reason = "; ".join(set(reasons)) if reasons else "Aggregated from multiple findings"

        return proposed_action, avg_confidence, combined_reason

    def _infer_action_from_finding(self, finding: Finding) -> ActionType:
        """
        Infer the likely action for a finding based on its entity type and source.
        This is a placeholder - in reality, this would come from the detection stage.

        Args:
            finding: Finding object

        Returns:
            ActionType enum
        """
        # This is a simplified mapping - in practice, the detector would provide the action
        # For now, we'll use conservative defaults based on entity type
        high_risk_types = {
            EntityType.EMAIL_ADDRESS,
            EntityType.PHONE_NUMBER,
            EntityType.FAX_NUMBER,
            EntityType.WEBSITE_URL,
            EntityType.MAILING_ADDRESS,
            EntityType.PERMIT_NUMBER,
            EntityType.PROFESSIONAL_SEAL,
            EntityType.REGISTRANT_NAME,
            EntityType.PE_RA_STAMP,
            EntityType.PROJECT_MANAGER_NAME,
            EntityType.ARCHITECT_OF_RECORD_NAME,
            EntityType.SPEC_WRITER_NAME,
            EntityType.REVIEWER_NAME,
            EntityType.PRICING_INFORMATION,
            EntityType.ALTERNATES_WITH_VALUES,
            EntityType.BONDING_INSURANCE_AMOUNTS,
            EntityType.LIQUIDATED_DAMAGES,
            EntityType.HEADERS_FOOTERS,
            EntityType.WATERMARKS,
            EntityType.PDF_METADATA,
            EntityType.BOOKMARKS,
            EntityType.COMMENTS_ANNOTATIONS,
            EntityType.EMBEDDED_FILE_PATHS,
            EntityType.REVISION_ISSUE_BLOCKS
        }

        medium_risk_types = {
            EntityType.OWNER_CLIENT_NAME,
            EntityType.ARCHITECT_FIRM_NAME,
            EntityType.ENGINEER_FIRM_NAME,
            EntityType.CONSULTANT_FIRM_NAME,
            EntityType.CM_GC_FIRM_NAME,
            EntityType.COMMISSIONING_AGENT_NAME,
            EntityType.PROJECT_NAME,
            EntityType.PROJECT_NUMBER,
            EntityType.CONTRACT_NUMBER,
            EntityType.NAMED_SUBCONTRACTOR,
            EntityType.NAMED_SUPPLIER,
            EntityType.OWNER_SPECIFIC_TERMS
        }

        if finding.entity_type in high_risk_types:
            return ActionType.REMOVE
        elif finding.entity_type in medium_risk_types:
            return ActionType.PSEUDONYMIZE
        else:
            # For gray areas and technical content, default to flag for review
            return ActionType.FLAG

    @staticmethod
    def _cluster_id(entity_type: EntityType, text: str) -> str:
        type_value = entity_type.value if hasattr(entity_type, "value") else str(entity_type)
        value = f"{type_value}:{' '.join(text.casefold().split())}"
        return f"{type_value}_{hashlib.sha1(value.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def _dedupe_spans(spans):
        seen = set()
        result = []
        for span in spans:
            key = (span.page_number, span.start_char, span.end_char, tuple(span.bbox))
            if key not in seen:
                seen.add(key)
                result.append(span)
        return result

    @staticmethod
    def _count_occurrences(spans) -> int:
        count = 0
        previous = None
        for span in sorted(spans, key=lambda s: (s.page_number, s.block_number, s.line_number, s.word_number)):
            key = (span.page_number, span.block_number, span.line_number)
            if previous is None or key != previous[:3] or span.word_number != previous[3] + 1:
                count += 1
            previous = (*key, span.word_number)
        return count

    @staticmethod
    def _fallback_occurrences(spans):
        return [[span] for span in spans]

    @staticmethod
    def _dedupe_occurrences(occurrences):
        seen = set()
        unique = []
        for occurrence in occurrences:
            key = tuple((s.page_number, s.start_char, s.end_char) for s in occurrence)
            if key and key not in seen:
                seen.add(key)
                unique.append((frozenset(key), occurrence))
        return [
            occurrence
            for keys, occurrence in unique
            if not any(keys < other_keys for other_keys, _ in unique)
        ]

    @staticmethod
    def _can_fuzzy_merge(entity_type, left: str, right: str) -> bool:
        # Numeric identifiers are distinct even when only one digit differs.
        if entity_type in {
            EntityType.PROJECT_NUMBER, EntityType.CONTRACT_NUMBER,
            EntityType.PERMIT_NUMBER, EntityType.PE_RA_STAMP,
        }:
            return False
        return True