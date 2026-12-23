"""
Review queue management for presenting entities to human reviewers.
"""
from typing import List, Dict, Any, Optional
from ..models.cluster import EntityCluster
from ..models.enums import ActionType, DecisionMaker
from ..models.finding import Finding
from ..policy.engine import PolicyEngine
import logging

logger = logging.getLogger(__name__)


class ReviewQueue:
    """Manages the queue of entities for human review."""

    def __init__(self, policy_engine: PolicyEngine):
        """
        Initialize the review queue.

        Args:
            policy_engine: Initialized PolicyEngine instance
        """
        self.policy_engine = policy_engine
        logger.info("ReviewQueue initialized")

    def build_review_queue(self, clusters: List[EntityCluster]) -> Dict[str, List[EntityCluster]]:
        """
        Build a tiered review queue from entity clusters.

        Args:
            clusters: List of EntityCluster objects

        Returns:
            Dictionary with tiers: 'auto', 'quick-confirm', 'review'
        """
        tiers = {
            'auto': [],
            'quick-confirm': [],
            'review': []
        }

        for cluster in clusters:
            if cluster.superseded_by:
                cluster.review_tier = "auto"
                tiers["auto"].append(cluster)
                continue
            if cluster.overlap_requires_review:
                cluster.review_tier = "review"
                tiers["review"].append(cluster)
                continue
            # Create a temporary finding to check review tier
            # In practice, we'd store the proposed action and confidence in the cluster
            tier = self._get_cluster_tier(cluster)
            cluster.review_tier = tier
            tiers[tier].append(cluster)

        # Sort each tier by priority (e.g., uncertainty, importance)
        tiers['review'] = self._sort_by_priority(tiers['review'], reverse=True)  # Highest priority first
        tiers['quick-confirm'] = self._sort_by_priority(tiers['quick-confirm'])
        tiers['auto'] = self._sort_by_priority(tiers['auto'])

        logger.info(f"Built review queue: {len(tiers['auto'])} auto, {len(tiers['quick-confirm'])} quick-confirm, {len(tiers['review'])} review")
        return tiers

    def _get_cluster_tier(self, cluster: EntityCluster) -> str:
        """
        Determine which review tier a cluster belongs to.

        Args:
            cluster: EntityCluster to evaluate

        Returns:
            Tier name: 'auto', 'quick-confirm', or 'review'
        """
        settings = self.policy_engine.settings_config.get('detection', {})
        auto_threshold = settings.get('confidence_threshold_auto_apply', 0.9)
        quick_threshold = settings.get('confidence_threshold_quick_confirm', 0.7)

        always_review = set(settings.get('always_review_entity_types', []))
        always_review.update(
            self.policy_engine.settings_config.get("safety", {}).get(
                "require_human_override_for", []
            )
        )
        auto_safe = set(settings.get('auto_apply_entity_types', [
            'email_address', 'phone_number', 'fax_number', 'website_url'
        ]))
        entity_type = cluster.entity_type.value
        proposed = cluster.proposed_action.value if hasattr(cluster.proposed_action, 'value') else cluster.proposed_action
        policy_action = cluster.policy_action.value if hasattr(cluster.policy_action, 'value') else cluster.policy_action
        llm_action = cluster.llm_action.value if hasattr(cluster.llm_action, 'value') else cluster.llm_action
        keep_types = set(settings.get('auto_accept_keep_entity_types', [
            'masterformat_structure',
            'materials_products',
            'astm_ansi_references',
            'execution_requirements',
            'generic_submittals',
            'code_standards',
            'definitions_abbreviations',
            'role_references',
            'generic_manufacturers',
            'headers_footers',
        ]))
        agreed_keep = (
            entity_type in keep_types
            and proposed == ActionType.KEEP.value
            and policy_action == ActionType.KEEP.value
            and llm_action == ActionType.KEEP.value
            and cluster.confidence >= auto_threshold
            and not cluster.action_conflict
        )
        if agreed_keep:
            return 'auto'
        if proposed == ActionType.FLAG.value:
            return 'review'
        if (
            cluster.learned_action is not None
            and cluster.confidence >= auto_threshold
            and not cluster.action_conflict
        ):
            return 'auto'
        if cluster.rule_auto_eligible and not cluster.action_conflict:
            return 'auto'
        if (proposed == ActionType.FLAG.value or cluster.action_conflict
                or entity_type in always_review):
            return 'review'
        if (cluster.sources and all(source.value == 'rule' for source in cluster.sources)
                and entity_type in auto_safe and cluster.confidence >= auto_threshold):
            return 'auto'
        elif cluster.confidence >= quick_threshold:
            return 'quick-confirm'
        else:
            return 'review'

    def _sort_by_priority(self, clusters: List[EntityCluster], reverse: bool = False) -> List[EntityCluster]:
        """
        Sort clusters by priority for review.

        Args:
            clusters: List of clusters to sort
            reverse: If True, highest priority first

        Returns:
            Sorted list of clusters
        """
        # Priority factors:
        # 1. Lower confidence first (more uncertain)
        # 2. Higher risk entity types first
        # 3. More occurrences first
        # 4. Appears in headers/footers first

        def priority_score(cluster: EntityCluster) -> float:
            score = 0.0

            # Lower confidence = higher priority (we want to review uncertain items first)
            score += (1.0 - cluster.confidence) * 0.4

            # Higher risk entity types
            high_risk_types = {
                'email_address', 'phone_number', 'fax_number', 'website_url', 'mailing_address',
                'permit_number', 'professional_seal', 'registrant_name', 'pe_ra_stamp',
                'project_manager_name', 'architect_of_record_name', 'spec_writer_name', 'reviewer_name',
                'pricing_information', 'alternates_with_values', 'bonding_insurance_amounts',
                'liquidated_damages', 'headers_footers', 'watermarks', 'pdf_metadata',
                'bookmarks', 'comments_annotations', 'embedded_file_paths', 'revision_issue_blocks'
            }
            if cluster.entity_type.value in high_risk_types:
                score += 0.3

            # More occurrences = higher priority
            score += min(cluster.total_occurrences / 100.0, 0.2)  # Cap at 0.2

            # Appears in headers/footers = higher priority
            header_footer_spans = [s for s in cluster.spans if s.zone.value in ['header', 'footer']]
            if len(header_footer_spans) > 0:
                score += 0.1

            return score

        return sorted(clusters, key=priority_score, reverse=reverse)

    def get_next_cluster_for_review(self, tiers: Dict[str, List[EntityCluster]]) -> Optional[EntityCluster]:
        """
        Get the next cluster for human review from the queue.

        Args:
            tiers: The tiered review queue

        Returns:
            Next cluster to review or None if queue is empty
        """
        # Review tier first (highest priority)
        if tiers['review']:
            return tiers['review'].pop(0)

        # Then quick-confirm
        if tiers['quick-confirm']:
            return tiers['quick-confirm'].pop(0)

        # Then auto (though these should be processed automatically)
        if tiers['auto']:
            return tiers['auto'].pop(0)

        return None

    def bulk_process_auto_tier(self, tiers: Dict[str, List[EntityCluster]],
                              pseudonymizer: Optional[Any] = None) -> List[Dict[str, Any]]:
        """
        Process all clusters in the auto tier automatically.

        Args:
            tiers: The tiered review queue
            pseudonymizer: Optional pseudonymizer for generating pseudonyms

        Returns:
            List of decisions made
        """
        decisions = []
        auto_clusters = tiers['auto']
        tiers['auto'] = []  # Clear the auto tier

        for cluster in auto_clusters:
            decision = self._make_auto_decision(cluster, pseudonymizer)
            decisions.append(decision)

        logger.info(f"Auto-processed {len(decisions)} clusters from auto tier")
        return decisions

    def _make_auto_decision(self, cluster: EntityCluster,
                           pseudonymizer: Optional[Any] = None) -> Dict[str, Any]:
        """
        Make an automatic decision for a cluster.

        Args:
            cluster: EntityCluster to make decision on
            pseudonymizer: Optional pseudonymizer

        Returns:
            Decision dictionary
        """
        # Determine action based on policy and cluster info
        action = (
            cluster.resolved_action
            if cluster.superseded_by and cluster.resolved_action
            else cluster.proposed_action
        )

        # Generate pseudonym if needed
        pseudonym = None
        if action == ActionType.PSEUDONYMIZE and pseudonymizer:
            pseudonym = pseudonymizer.get_pseudonym(
                cluster.canonical_text, cluster.entity_type, cluster.entity_id
            )

        decision = {
            'cluster_id': cluster.cluster_id,
            'action': action.value,
            'decision_maker': DecisionMaker.AUTO.value,
            'pseudonym': pseudonym,
            'scope': 'all',
            'applies_to_pages': cluster.pages.copy(),
            'applies_to_contexts': [],
            'timestamp': self._get_current_timestamp(),
            'reason': (
                cluster.resolution_reason
                if cluster.superseded_by and cluster.resolution_reason
                else f"Auto-applied based on policy: {cluster.reason}"
            ),
            'overridden': False
        }

        return decision

    def _get_current_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        from datetime import datetime
        return datetime.now().isoformat()

    def apply_human_decision(self, cluster: EntityCluster, action: ActionType,
                            decision_maker: DecisionMaker, pseudonym: Optional[str] = None,
                            scope: str = "all", applies_to_pages: List[int] = None,
                            applies_to_contexts: List[str] = None,
                            reason: Optional[str] = None,
                            overridden: bool = False) -> Dict[str, Any]:
        """
        Apply a human-made decision to a cluster.

        Args:
            cluster: EntityCluster the decision applies to
            action: Action taken
            decision_maker: Who made the decision
            pseudonym: Pseudonym used (if action is pseudonymize)
            scope: Scope of the decision
            applies_to_pages: Specific pages if scope is specific_pages
            applies_to_contexts: Specific contexts if scope is specific_context
            reason: Human-provided reason
            overridden: Whether this overrode an auto-proposed action

        Returns:
            Decision dictionary
        """
        decision = {
            'cluster_id': cluster.cluster_id,
            'action': action.value,
            'decision_maker': decision_maker.value,
            'pseudonym': pseudonym,
            'scope': scope,
            'applies_to_pages': applies_to_pages or [],
            'applies_to_contexts': applies_to_contexts or [],
            'timestamp': self._get_current_timestamp(),
            'reason': reason or "Human decision",
            'overridden': overridden
        }

        return decision