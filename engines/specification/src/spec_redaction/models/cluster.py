"""
Pydantic models for entity clustering and decisions.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from .enums import EntityType, DetectionSource, ActionType, DecisionMaker
from .document import Span


class EntityCluster(BaseModel):
    """A group of similar entity variants that should receive the same action."""
    cluster_id: str = Field(..., description="Stable identifier for this entity cluster")
    canonical_text: str = Field(..., description="The canonical form of the entity")
    variants: List[str] = Field(default_factory=list, description="All observed variants of this entity")
    entity_type: EntityType = Field(..., description="Type of entity")
    entity_id: Optional[str] = Field(None, description="Stable profile entity identifier")
    total_occurrences: int = Field(..., ge=1, description="Total number of occurrences across document")
    pages: List[int] = Field(default_factory=list, description="Page numbers where entity appears")
    proposed_action: ActionType = Field(..., description="Suggested action (from LLM or rules)")
    proposed_by: DecisionMaker = Field(default=DecisionMaker.AUTO, description="Who/what proposed the action")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the proposed action")
    reason: Optional[str] = Field(None, description="Explanation for the proposed action")
    spans: List[Span] = Field(default_factory=list, description="All spans where this entity appears")
    occurrences: List[List[Span]] = Field(default_factory=list, description="Word spans grouped by occurrence")
    context_snippets: List[str] = Field(default_factory=list, description="Context snippets for each occurrence")
    sources: List[DetectionSource] = Field(default_factory=list)
    action_conflict: bool = False
    classification_uncertain: bool = False
    llm_action: Optional[ActionType] = None
    policy_action: Optional[ActionType] = Field(
        None, description="Action recommended by the configured policy"
    )
    llm_confidence: Optional[str] = Field(
        None, description="Categorical confidence reported by the LLM"
    )
    llm_basis: Optional[str] = Field(
        None, description="Classification basis reported by the LLM"
    )
    llm_reason: Optional[str] = Field(
        None, description="Reason reported by the LLM"
    )
    learned_action: Optional[ActionType] = Field(
        None, description="Confirmed action loaded from the learned lexicon"
    )
    rule_auto_eligible: bool = False
    review_tier: Optional[str] = Field(
        None, description="Review queue tier assigned to this cluster"
    )
    resolved_action: Optional[ActionType] = Field(
        None, description="Concrete action after overlap reconciliation"
    )
    pre_overlap_action: Optional[ActionType] = Field(
        None, description="Concrete action before overlap reconciliation"
    )
    resolution_reason: Optional[str] = Field(
        None, description="Explanation of overlap action resolution"
    )
    superseded_by: Optional[str] = Field(
        None, description="Cluster ID whose action fully covers this cluster"
    )
    overlap_requires_review: bool = Field(
        default=False,
        description="Whether low-confidence overlap resolution requires human review",
    )
    considered_but_kept: List[str] = Field(
        default_factory=list,
        description="Potential entities the LLM considered but intentionally kept",
    )


class Decision(BaseModel):
    """A final decision made on an entity cluster (by human or auto)."""
    cluster_id: str = Field(..., description="Reference to the entity cluster")
    action: ActionType = Field(..., description="Final action taken")
    decision_maker: DecisionMaker = Field(..., description="Who made the decision")
    pseudonym: Optional[str] = Field(None, description="Pseudonym used if action is pseudonymize")
    scope: Literal["all", "specific_pages", "specific_context"] = Field(
        default="all", description="Scope of the decision"
    )
    applies_to_pages: List[int] = Field(default_factory=list, description="Specific pages if scope is specific_pages")
    applies_to_contexts: List[str] = Field(default_factory=list, description="Specific contexts if scope is specific_context")
    timestamp: str = Field(..., description="When the decision was made (ISO format)")
    reason: Optional[str] = Field(None, description="Human-provided reason for the decision")
    overridden: bool = Field(default=False, description="Whether this overrode an auto-proposed action")

    class Config:
        use_enum_values = True