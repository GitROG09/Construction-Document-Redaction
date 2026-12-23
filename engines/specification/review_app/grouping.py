"""Streamlit adapters for core overlap grouping."""

from __future__ import annotations

from typing import Any, List, Sequence

from spec_redaction.clustering.overlap import build_overlap_groups


def build_groups(clusters: Sequence[Any], threshold: float = 0.6) -> List[List[Any]]:
    """Group active clusters for review; fully superseded clusters are hidden."""
    return build_overlap_groups(
        clusters, threshold, include_superseded=False
    )


TIER_RANK = {"auto": 0, "quick-confirm": 1, "review": 2}


def group_tier(group: Sequence[Any]) -> str:
    """Return the most demanding review tier represented by a group."""
    return max(
        (cluster.review_tier or "review" for cluster in group),
        key=lambda tier: TIER_RANK.get(tier, 2),
    )
