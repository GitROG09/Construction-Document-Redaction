"""Regression checks for centralized ordering and overlap reconciliation."""
from types import SimpleNamespace

from spec_redaction.clustering.overlap import build_overlap_groups
from spec_redaction.models.cluster import ActionType, EntityCluster
from spec_redaction.models.document import Span
from spec_redaction.models.enums import (
    DecisionMaker,
    EntityType,
    PROTECTION_RANK,
    more_protective_action,
)
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.review.queue import ReviewQueue


def _cluster(
    cluster_id: str,
    entity_type: EntityType,
    action: ActionType,
    spans: list[Span],
) -> EntityCluster:
    return EntityCluster(
        cluster_id=cluster_id,
        canonical_text=" ".join(span.text for span in spans),
        variants=[" ".join(span.text for span in spans)],
        entity_type=entity_type,
        total_occurrences=1,
        pages=[1],
        proposed_action=action,
        proposed_by=DecisionMaker.AUTO,
        confidence=0.95,
        spans=spans,
        occurrences=[spans],
    )


def test_shared_protection_rank_has_no_flag_entry() -> None:
    assert PROTECTION_RANK == {
        ActionType.KEEP: 0,
        ActionType.GENERALIZE: 1,
        ActionType.PSEUDONYMIZE: 2,
        ActionType.REMOVE: 3,
    }
    assert more_protective_action(
        ActionType.GENERALIZE, ActionType.PSEUDONYMIZE, ActionType.REMOVE
    ) == ActionType.REMOVE


def test_cluster_overlap_resolution_supersedes_fully_covered_keep() -> None:
    spans = [
        Span(
            text="DCTypeF",
            start_char=0,
            end_char=7,
            page_number=1,
            bbox=[72, 100, 130, 115],
            block_number=0,
            line_number=0,
            word_number=0,
        )
    ]
    keep_cluster = _cluster(
        "header-context", EntityType.HEADERS_FOOTERS, ActionType.KEEP, spans
    )
    remove_cluster = _cluster(
        "footer-id",
        EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
        ActionType.REMOVE,
        spans,
    )
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "safety": {
            "autonomous_actions": {
                "headers_footers": "remove",
                "header_footer_project_identifiers": "remove",
            }
        }
    }

    pipeline._reconcile_cluster_overlaps([keep_cluster, remove_cluster])

    assert remove_cluster.resolved_action == ActionType.REMOVE
    assert keep_cluster.resolved_action == ActionType.REMOVE
    assert keep_cluster.superseded_by == remove_cluster.cluster_id
    assert "header_footer_project_identifiers (remove)" in keep_cluster.resolution_reason
    tiers = ReviewQueue(SimpleNamespace(settings_config={
        "detection": {
            "confidence_threshold_auto_apply": 0.9,
            "confidence_threshold_quick_confirm": 0.7,
        }
    })).build_review_queue([keep_cluster, remove_cluster])
    assert keep_cluster in tiers["auto"]
    assert keep_cluster.review_tier == "auto"
    auto_decisions = ReviewQueue(SimpleNamespace(settings_config={
        "detection": {}
    })).bulk_process_auto_tier(tiers)
    assert next(
        decision for decision in auto_decisions
        if decision["cluster_id"] == keep_cluster.cluster_id
    )["action"] == "remove"
    review_groups = build_overlap_groups(
        [keep_cluster, remove_cluster], include_superseded=False
    )
    assert review_groups == [[remove_cluster]]


def test_partial_overlap_is_grouped_but_not_superseded() -> None:
    overlapping = Span(
        text="Project",
        start_char=0,
        end_char=7,
        page_number=1,
        bbox=[10, 10, 60, 20],
        block_number=0,
        line_number=0,
        word_number=0,
    )
    overlapping_second = Span(
        text="Name",
        start_char=8,
        end_char=12,
        page_number=1,
        bbox=[62, 10, 90, 20],
        block_number=0,
        line_number=0,
        word_number=1,
    )
    unique = Span(
        text="Revision",
        start_char=13,
        end_char=21,
        page_number=1,
        bbox=[92, 10, 140, 20],
        block_number=0,
        line_number=0,
        word_number=2,
    )
    primary = _cluster(
        "primary",
        EntityType.PROJECT_NAME,
        ActionType.PSEUDONYMIZE,
        [overlapping, overlapping_second],
    )
    broader = _cluster(
        "broad",
        EntityType.HEADERS_FOOTERS,
        ActionType.KEEP,
        [overlapping, overlapping_second, unique],
    )
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"safety": {"autonomous_actions": {}}}

    pipeline._reconcile_cluster_overlaps([primary, broader])

    assert broader.superseded_by is None
    assert broader.resolution_reason
    assert len(build_overlap_groups([primary, broader])) == 1


def test_low_confidence_overlap_does_not_suppress_review() -> None:
    spans = [
        Span(
            text="ASTM",
            start_char=0,
            end_char=4,
            page_number=1,
            bbox=[72, 100, 110, 115],
            block_number=0,
            line_number=0,
            word_number=0,
        )
    ]
    keep = _cluster(
        "technical-keep", EntityType.ASTM_ANSI_REFERENCES, ActionType.KEEP, spans
    )
    supplier = _cluster(
        "weak-supplier", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE, spans
    )
    supplier.confidence = 0.7
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "detection": {"confidence_threshold_auto_apply": 0.9},
        "safety": {"autonomous_actions": {}},
    }

    pipeline._reconcile_cluster_overlaps([keep, supplier])
    queue = ReviewQueue(SimpleNamespace(settings_config={
        "detection": {
            "confidence_threshold_auto_apply": 0.9,
            "confidence_threshold_quick_confirm": 0.7,
        }
    }))
    tiers = queue.build_review_queue([keep, supplier])

    assert keep.superseded_by is None
    assert supplier.superseded_by is None
    assert keep.overlap_requires_review
    assert supplier.overlap_requires_review
    assert keep in tiers["review"]
    assert supplier in tiers["review"]


def test_superseded_decision_tracks_final_human_keep() -> None:
    spans = [
        Span(
            text="ASTM C 840",
            start_char=0,
            end_char=10,
            page_number=1,
            bbox=[72, 100, 150, 115],
            block_number=0,
            line_number=0,
            word_number=0,
        )
    ]
    standard = _cluster(
        "standard", EntityType.ASTM_ANSI_REFERENCES, ActionType.KEEP, spans
    )
    supplier = _cluster(
        "sweep", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE, spans
    )
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "detection": {"confidence_threshold_auto_apply": 0.9},
        "safety": {"autonomous_actions": {}},
    }
    pipeline._reconcile_cluster_overlaps([standard, supplier])
    decisions = [
        {
            "cluster_id": "standard",
            "action": "pseudonymize",
            "pseudonym": "ENTITY_1",
            "decision_maker": "auto",
        },
        {
            "cluster_id": "sweep",
            "action": "keep",
            "pseudonym": None,
            "decision_maker": "human",
        },
    ]

    refreshed = pipeline._refresh_superseded_decisions(
        [standard, supplier], decisions
    )
    sweep_decision = next(
        decision for decision in refreshed if decision["cluster_id"] == "standard"
    )
    assert standard.superseded_by == supplier.cluster_id
    assert sweep_decision["action"] == "keep"
    assert sweep_decision["pseudonym"] is None


if __name__ == "__main__":
    test_shared_protection_rank_has_no_flag_entry()
    test_cluster_overlap_resolution_supersedes_fully_covered_keep()
    test_partial_overlap_is_grouped_but_not_superseded()
    test_low_confidence_overlap_does_not_suppress_review()
    test_superseded_decision_tracks_final_human_keep()
    print("All overlap reconciliation regression checks passed.")
