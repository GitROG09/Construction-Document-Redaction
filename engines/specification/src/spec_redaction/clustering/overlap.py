"""Core span-overlap grouping and action reconciliation helpers."""
from __future__ import annotations

from typing import Any, List, Sequence, Set, Tuple


def span_keys(item: Any) -> Set[Tuple[int, int, int]]:
    return {
        (span.page_number, span.start_char, span.end_char)
        for span in item.spans
    }


def jaccard(left: Set, right: Set) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def build_overlap_groups(
    items: Sequence[Any],
    threshold: float = 0.6,
    *,
    include_superseded: bool = True,
) -> List[List[Any]]:
    """Group by shared identity or substantial overlap in source span locations."""
    eligible = [
        item for item in items
        if include_superseded or not getattr(item, "superseded_by", None)
    ]
    keys = {id(item): span_keys(item) for item in eligible}
    groups: List[List[Any]] = []
    for item in eligible:
        for group in groups:
            if any(
                (
                    item.entity_id
                    and member.entity_id
                    and item.entity_id == member.entity_id
                )
                or jaccard(keys[id(item)], keys[id(member)]) >= threshold
                for member in group
            ):
                group.append(item)
                break
        else:
            groups.append([item])
    return groups
