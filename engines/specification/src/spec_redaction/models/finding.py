"""
Pydantic models for findings (potential entities) detected by various detectors.
"""
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional
from ..models.enums import EntityType, DetectionSource, ActionType
from .document import Span, ZoneType


class Finding(BaseModel):
    """A detected entity that requires a redaction/pseudonymization decision."""
    entity_text: str = Field(..., description="The exact text of the entity")
    entity_type: EntityType = Field(..., description="Type of entity")
    source: DetectionSource = Field(..., description="How this entity was detected")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    reason: Optional[str] = Field(None, description="Explanation for the detection")
    spans: List[Span] = Field(default_factory=list, description="Where this entity appears in the document")
    occurrences: List[List[Span]] = Field(default_factory=list, description="Word spans for each matched occurrence")
    context_snippet: Optional[str] = Field(None, description="Surrounding text for context")
    # Fields populated by policy engine
    recommended_action: Optional[ActionType] = Field(None, description="Recommended action from policy")
    needs_review: Optional[bool] = Field(None, description="Whether human review is needed")
    should_auto_apply: Optional[bool] = Field(None, description="Whether action can be auto-applied")
    llm_action: Optional[ActionType] = Field(None, description="LLM suggestion before policy resolution")
    policy_action: Optional[ActionType] = Field(None, description="Policy default action")
    entity_id: Optional[str] = Field(None, description="Stable profile entity identifier")
    decision_basis: Optional[str] = Field(None, description="LLM classification basis")
    llm_confidence: Optional[str] = Field(None, description="Categorical LLM confidence")
    action_conflict: bool = Field(default=False, description="LLM suggestion disagreed with policy")
    evidence: Dict[str, Any] = Field(default_factory=dict)
    learned_action: Optional[ActionType] = None
    rule_auto_eligible: bool = False

    class Config:
        use_enum_values = True