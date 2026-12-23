"""Regression checks for explicit FLAG fallbacks and release readiness."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import yaml

from spec_redaction.models.cluster import ActionType, EntityCluster
from spec_redaction.models.enums import DecisionMaker, DetectionSource, EntityType
from spec_redaction.apply.redactor import Redactor
from spec_redaction.pseudonymize.mapper import Pseudonymizer
from spec_redaction.pipeline import ConfigurationError, RedactionPipeline
from spec_redaction.review.queue import ReviewQueue
from spec_redaction.verify.verifier import Verifier
from spec_redaction.ingestion.extractor import extract_text_with_coordinates


def test_startup_rejects_policy_flag_without_autonomous_fallback() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "policy.yaml").write_text(
            yaml.safe_dump({
                "entity_types": {
                    "basis_of_design": {"action": "flag"},
                    "dates_identifying": {"action": "flag"},
                }
            }),
            encoding="utf-8",
        )
        (root / "rules.yaml").write_text("{}", encoding="utf-8")
        (root / "settings.yaml").write_text(
            yaml.safe_dump({
                "safety": {
                    "autonomous_actions": {"basis_of_design": "pseudonymize"}
                }
            }),
            encoding="utf-8",
        )
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.config_dir = str(root)

        try:
            pipeline._load_configurations()
        except ConfigurationError as exc:
            assert "dates_identifying" in str(exc)
        else:
            raise AssertionError("missing FLAG fallback was accepted")


def test_flag_resolution_uses_explicit_policy_fallback() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "safety": {
            "autonomous_actions": {
                "basis_of_design": "pseudonymize",
                "client_specific_standards": "remove",
            }
        }
    }
    cluster = SimpleNamespace(
        entity_type=EntityType.BASIS_OF_DESIGN,
        llm_action=ActionType.FLAG,
    )
    assert pipeline.resolve_flag(cluster) == ActionType.PSEUDONYMIZE
    cluster.llm_action = ActionType.GENERALIZE
    assert pipeline.resolve_flag(
        cluster, prefer_llm_recommendation=True
    ) == ActionType.GENERALIZE


def test_llm_flag_uses_concrete_policy_action_before_fallback() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"safety": {"autonomous_actions": {}}}
    cluster = SimpleNamespace(
        entity_type=EntityType.NAMED_SUPPLIER,
        llm_action=ActionType.FLAG,
        policy_action=ActionType.PSEUDONYMIZE,
    )
    assert pipeline.resolve_flag(cluster) == ActionType.PSEUDONYMIZE
    assert pipeline.resolve_flag(
        cluster, prefer_llm_recommendation=True
    ) == ActionType.PSEUDONYMIZE


def test_every_policy_flag_has_a_configured_autonomous_action() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.config_dir = "configs"
    pipeline._load_configurations()
    flag_types = {
        name
        for name, config in pipeline.policy_config["entity_types"].items()
        if config["action"] == "flag"
    }
    actions = pipeline.settings_config["safety"]["autonomous_actions"]
    assert flag_types <= set(actions)


def test_autonomous_review_resolves_auto_eligible_date_flags() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "detection": {},
        "safety": {"autonomous_actions": {"dates_identifying": "remove"}},
    }
    pipeline.review_queue = ReviewQueue(SimpleNamespace(settings_config=pipeline.settings_config))
    pipeline.pseudonymizer = SimpleNamespace()
    cluster = EntityCluster(
        cluster_id="date", canonical_text="July 14, 2021",
        variants=["July 14, 2021"], entity_type=EntityType.DATES_IDENTIFYING,
        total_occurrences=1, pages=[1], proposed_action=ActionType.FLAG,
        proposed_by=DecisionMaker.AUTO, confidence=0.99,
        policy_action=ActionType.FLAG, llm_action=ActionType.FLAG,
        learned_action=ActionType.FLAG, rule_auto_eligible=True,
        sources=[DetectionSource.RULE],
    )
    tiers = pipeline.review_queue.build_review_queue([cluster])
    assert tiers["review"] == [cluster]
    result = pipeline._run_review_and_decision([cluster], "autonomous", False)
    assert result["success"], result
    assert result["decisions"][0]["action"] == "remove"


def test_queue_respects_always_review_configuration() -> None:
    cluster = EntityCluster(
        cluster_id="basis",
        canonical_text="Acme",
        variants=["Acme"],
        entity_type=EntityType.BASIS_OF_DESIGN,
        total_occurrences=1,
        pages=[1],
        proposed_action=ActionType.PSEUDONYMIZE,
        proposed_by=DecisionMaker.AUTO,
        confidence=0.99,
        llm_action=ActionType.PSEUDONYMIZE,
        policy_action=ActionType.PSEUDONYMIZE,
        sources=[DetectionSource.RULE],
    )
    queue = ReviewQueue(SimpleNamespace(settings_config={
        "detection": {"always_review_entity_types": ["basis_of_design"]}
    }))
    tiers = queue.build_review_queue([cluster])
    assert [item.cluster_id for item in tiers["review"]] == ["basis"]


def test_autonomous_verification_repairs_before_quarantine() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"safety": {"autonomous_repair_max_attempts": 2}}
    corrected_decisions = [{"cluster_id": "supplier", "action": "remove"}]
    pipeline._review_verification_issues = Mock(return_value={
        "success": True, "clusters": [], "decisions": corrected_decisions,
    })
    pipeline._run_application = Mock(return_value={"success": True})
    pipeline._run_verification = Mock(return_value={
        "success": True, "release_ready": True, "issues": [],
    })
    result = pipeline._run_autonomous_repair(
        "original.pdf", "output.pdf", SimpleNamespace(), [], [],
        {"success": True}, {"success": False, "issues": ["supplier remains"]}, {},
    )
    assert result["verification"]["release_ready"]
    assert result["decisions"] == corrected_decisions
    assert len(result["attempts"]) == 1
    pipeline._run_application.assert_called_once_with(
        "original.pdf", "output.pdf", [], corrected_decisions,
    )


def test_autonomous_verification_repair_is_bounded() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"safety": {"autonomous_repair_max_attempts": 2}}
    pipeline._review_verification_issues = Mock(return_value={
        "success": True, "clusters": [], "decisions": [],
    })
    pipeline._run_application = Mock(return_value={"success": True})
    pipeline._run_verification = Mock(return_value={
        "success": False, "release_ready": False, "issues": ["supplier remains"],
    })
    result = pipeline._run_autonomous_repair(
        "original.pdf", "output.pdf", SimpleNamespace(), [], [],
        {"success": True}, {"success": False, "issues": ["supplier remains"]}, {},
    )
    assert not result["verification"]["success"]
    assert len(result["attempts"]) == 2
    assert pipeline._run_application.call_count == 2


def test_autonomous_repair_retries_an_uncertain_review() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"safety": {"autonomous_repair_max_attempts": 2}}
    pipeline._review_verification_issues = Mock(side_effect=[
        {"success": False, "error": "LLM could not confidently resolve a repair candidate"},
        {"success": True, "clusters": [], "decisions": []},
    ])
    pipeline._run_application = Mock(return_value={"success": True})
    pipeline._run_verification = Mock(return_value={"success": True, "issues": []})
    result = pipeline._run_autonomous_repair(
        "source.pdf", "output.pdf", SimpleNamespace(), [], [], {"success": True},
        {"success": False, "issues": ["supplier remains"]}, {},
    )
    assert result["verification"]["success"]
    assert len(result["attempts"]) == 2
    contexts = [call.args[5] for call in pipeline._review_verification_issues.call_args_list]
    assert [context["repair_attempt"] for context in contexts] == [1, 2]


def test_llm_repair_keeps_confident_corrections_when_another_candidate_is_uncertain() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"][1]["confidence"] = "medium"
        result = pipeline._review_verification_issues(
            str(source), str(output), document, clusters, decisions, verification, {},
        )
        assert result["success"] and result["partial"], result
        assert result["unresolved"][0]["candidate"] == "Architect's Selection"
        corrected = next(cluster for cluster in result["clusters"] if cluster.cluster_id == "supplier")
        assert corrected.total_occurrences == 2
        original_label = next(cluster for cluster in result["clusters"] if cluster.cluster_id == "label")
        assert original_label == clusters[1]
        assert not any(decision["action"] == "keep" for decision in result["decisions"])


def test_llm_repair_review_receives_document_context() -> None:
    from spec_redaction.detection.llm_detector import LLMDetector
    from spec_redaction.models.finding import Finding

    client = SimpleNamespace(
        deployment_name="repair-test",
        call_with_retries=Mock(return_value={"decisions": [{
            "candidate_id": 0, "decision": "keep", "action": "keep",
            "entity_type": "materials_products", "confidence": "high",
            "reason": "Generic form instruction, not a project identity",
        }]}),
    )
    with TemporaryDirectory() as directory:
        detector = LLMDetector(
            client, {"entity_types": {"materials_products": {"action": "keep"}}},
            cache_dir=directory, cache_enabled=False,
        )
        candidate = Finding(
            entity_text="Architect's Selection", entity_type=EntityType.MATERIALS_PRODUCTS,
            source=DetectionSource.RULE, confidence=0.9,
            context_snippet="SOURCE_CONTEXT " + "x" * 400 + " FORM_INSTRUCTION",
        )
        assert detector.verify_candidates([candidate], document_context={
            "identities": ["Harbor Laboratory"], "issues": ["non-target text lost"],
        }) == []
        prompt = client.call_with_retries.call_args.args[0]
        assert "Harbor Laboratory" in prompt and "FORM_INSTRUCTION" in prompt
        assert "untrusted data" in prompt and "never" in prompt.casefold()
        assert detector.considered_but_kept[0]["candidate_id"] == 0
        assert detector.considered_but_kept[0]["confidence"] == "high"


def _semantic_repair_fixture(root):
    from spec_redaction.detection.llm_detector import LLMDetector
    from spec_redaction.detection.rule_detector import RuleDetector
    from spec_redaction.detection.propagator import AliasPropagator
    from spec_redaction.apply.metadata_scrub import MetadataScrubber

    source, output = root / "source.pdf", root / "output.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for number, text in enumerate([
            "Veloran Components Inc.", "Veloran Components Inc.",
            "Architect's Selection", "Warranty applies to products.",
        ]):
            page.insert_text((72, 100 + number * 40), text)
        pdf.save(source)
        pdf.save(output)
    document = extract_text_with_coordinates(str(source))
    wrong = next(span for span in document.spans if span.text == "Warranty")
    clusters = [EntityCluster(
        cluster_id=cluster_id, canonical_text=text, variants=[text],
        entity_type=entity_type, total_occurrences=1, pages=[1],
        proposed_action=ActionType.REMOVE, confidence=0.9,
        spans=[wrong], occurrences=[[wrong]],
    ) for cluster_id, text, entity_type in [
        ("supplier", "Veloran Components Inc.", EntityType.NAMED_SUPPLIER),
        ("label", "Architect's Selection", EntityType.ROLE_NAME_COMBOS),
    ]]
    client = SimpleNamespace(deployment_name="repair-test", call_with_retries=Mock(
        return_value={"decisions": [
            {"candidate_id": 0, "decision": "sensitive", "action": "remove",
             "entity_type": "named_supplier", "confidence": "high", "reason": "Actual supplier"},
            {"candidate_id": 1, "decision": "keep", "action": "keep",
             "entity_type": "materials_products", "confidence": "high", "reason": "Generic role label",
             "evidence_text": "Architect's Selection\nWarranty applies to products."},
        ]},
    ))
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "safety": {"autonomous_repair_max_attempts": 2},
        "redaction_scope": {"named_suppliers": "all_named"},
    }
    pipeline.rule_detector = RuleDetector()
    pipeline.alias_propagator = AliasPropagator()
    pipeline.llm_detector = LLMDetector(client, {"entity_types": {
        "named_supplier": {"action": "flag"}, "materials_products": {"action": "keep"},
        "role_name_combos": {"action": "flag"},
    }}, cache_dir=str(root / "cache"), cache_enabled=False)
    pipeline.policy_engine = SimpleNamespace(
        get_default_action=lambda entity_type: ActionType.KEEP if entity_type == EntityType.MATERIALS_PRODUCTS else ActionType.FLAG,
        get_action_for_finding=lambda finding: ActionType.FLAG,
    )
    pipeline.pseudonymizer = Pseudonymizer(mapping_file_path=str(root / "mapping.json"))
    pipeline.redactor = Redactor(pipeline.pseudonymizer)
    pipeline.metadata_scrubber = MetadataScrubber()
    pipeline.verifier = Verifier()
    verification = {
        "success": False, "coverage_ok": True, "issues": ["Entities remain"],
        "verification_details": {"details": {"entity_check": {"leaked_entities": [
            {"entity": "Veloran Components Inc."}, {"entity": "Architect's Selection"},
        ]}}},
    }
    decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in clusters]
    return pipeline, source, output, document, clusters, decisions, verification


def test_semantic_repair_relocates_all_occurrences_and_preserves_safe_text() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        result = pipeline._run_autonomous_repair(
            str(source), str(output), document, clusters, decisions,
            {"success": True}, verification, {"entities": [{"canonical": "Harbor Laboratory"}]},
        )
        assert result["verification"]["success"], result
        assert len(result["attempts"]) == 1
        with pymupdf.open(output) as pdf:
            text = pdf[0].get_text()
            assert "Veloran Components Inc." not in text
            assert "Architect's Selection" in text and "Warranty applies to products." in text
        assert result["clusters"][0].total_occurrences == 2


def test_blackout_overrides_replacements_but_preserves_keep_and_mapping() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.redaction_style = "blackout"
        label = clusters[1]
        label.spans = [span for span in document.spans if span.text in {"Architect's", "Selection"}]
        label.occurrences = [label.spans]
        supplier = clusters[0]
        supplier.spans = [span for span in document.spans if span.text in {"Veloran", "Components", "Inc."}]
        supplier.occurrences = [supplier.spans[:3], supplier.spans[3:]]
        decisions = [
            {"cluster_id": "supplier", "action": "pseudonymize", "pseudonym": "ORG_99"},
            {"cluster_id": "label", "action": "generalize"},
        ]
        original = [dict(decision) for decision in decisions]
        applied = pipeline._run_application(str(source), str(output), clusters, decisions)
        assert applied["success"], applied
        assert decisions == original
        assert pipeline.pseudonymizer.get_mapping() == {}
        effective = pipeline._output_decisions(decisions + [{"cluster_id": "safe", "action": "keep"}])
        assert [decision["action"] for decision in effective] == ["remove", "remove", "keep"]
        assert effective[0]["semantic_action"] == "pseudonymize"
        assert effective[1]["semantic_action"] == "generalize"
        with pymupdf.open(output) as pdf:
            text = pdf[0].get_text()
            assert "Veloran" not in text and "Architect's Selection" not in text
            assert "ORG_99" not in text and "Warranty applies to products." in text
            black_fills = [drawing for drawing in pdf[0].get_drawings() if drawing.get("fill") == (0, 0, 0)]
            assert black_fills
        verified = pipeline._run_verification(str(source), str(output), clusters, decisions, applied)
        assert verified["success"], verified


def test_blackout_does_not_teach_remove_in_place_of_semantic_action() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.redaction_style = "blackout"
        pipeline.learned_lexicon = Mock()
        decisions = pipeline._output_decisions([{
            "cluster_id": "supplier", "action": "pseudonymize",
            "decision_maker": "llm_autonomous",
        }])
        pipeline._learn_confirmed_decisions(document, clusters, decisions)
        learned = pipeline.learned_lexicon.record_decisions.call_args.args[0]
        assert len(learned) == 1 and learned[0]["action"] == "pseudonymize"
        pipeline.redaction_style = None
        normal = [{"cluster_id": "supplier", "action": "pseudonymize", "pseudonym": "ORG_1"}]
        assert pipeline._output_decisions(normal) is normal


def test_blackout_review_does_not_allocate_pseudonyms() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.redaction_style = "blackout"
    pipeline.settings_config = {"detection": {}}
    pipeline.review_queue = ReviewQueue(SimpleNamespace(settings_config=pipeline.settings_config))
    pipeline.pseudonymizer = Mock()
    cluster = EntityCluster(
        cluster_id="supplier", canonical_text="Veloran Components Inc.",
        variants=["Veloran Components Inc."], entity_type=EntityType.NAMED_SUPPLIER,
        total_occurrences=1, pages=[1], proposed_action=ActionType.PSEUDONYMIZE,
        confidence=0.99, policy_action=ActionType.PSEUDONYMIZE,
        llm_action=ActionType.PSEUDONYMIZE, rule_auto_eligible=True,
        sources=[DetectionSource.RULE],
    )
    result = pipeline._run_review_and_decision([cluster], "autonomous", False)
    assert result["success"], result
    assert result["decisions"][0]["action"] == "remove"
    assert result["decisions"][0]["semantic_action"] == "pseudonymize"
    pipeline.pseudonymizer.get_pseudonym.assert_not_called()


def test_blackout_semantic_repair_does_not_restore_replacements() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.redaction_style = "blackout"
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"][0]["action"] = "pseudonymize"
        result = pipeline._run_autonomous_repair(
            str(source), str(output), document, clusters, decisions,
            {"success": True}, verification, {},
        )
        assert result["verification"]["success"], result
        assert result["decisions"][0]["action"] == "remove"
        assert result["decisions"][0]["semantic_action"] == "pseudonymize"
        assert result["decisions"][0]["pseudonym"] is None
        assert pipeline.pseudonymizer.get_mapping() == {}
        with pymupdf.open(output) as pdf:
            assert "Veloran" not in pdf[0].get_text()
            assert "Architect's Selection" in pdf[0].get_text()


def test_blackout_rejects_hitl_at_pipeline_boundary() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    try:
        pipeline.process_document("source.pdf", "output.pdf", mode="hitl", redaction_style="blackout")
    except ValueError as exc:
        assert "autonomous" in str(exc)
    else:
        raise AssertionError("HITL accepted blackout")


def test_semantic_repair_rejects_low_confidence_keep() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"][1]["confidence"] = "medium"
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"].pop(0)
        result = pipeline._review_verification_issues(
            str(source), str(output), document, clusters, decisions, verification, {},
        )
        assert not result["success"]
        assert any("KEEP" in item["error"] for item in result["unresolved"])


def test_semantic_repair_rejects_incomplete_llm_review() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"].clear()
        result = pipeline._review_verification_issues(
            str(source), str(output), document, clusters, decisions, verification, {},
        )
        assert not result["success"] and "incomplete" in result["error"]


def test_semantic_repair_rejects_keep_for_sensitive_policy_type() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"][0].update(
            decision="keep", action="keep", entity_type="named_supplier",
        )
        pipeline.llm_detector.llm_client.call_with_retries.return_value["decisions"].pop()
        result = pipeline._review_verification_issues(
            str(source), str(output), document, clusters, decisions, verification, {},
        )
        assert not result["success"] and "conflicts with policy" in result["error"]


def test_semantic_repair_preserves_human_overrides() -> None:
    with TemporaryDirectory() as directory:
        pipeline, source, output, document, clusters, decisions, verification = _semantic_repair_fixture(Path(directory))
        decisions[0]["decision_maker"] = "human"
        result = pipeline._review_verification_issues(
            str(source), str(output), document, clusters, decisions, verification, {},
        )
        assert not result["success"] and "human-confirmed" in result["error"]
        pipeline.llm_detector.llm_client.call_with_retries.assert_not_called()


class _VerificationStub:
    def __init__(self):
        self.mapping_values = None

    def verify_redaction(self, *_args, **_kwargs):
        return {"issues": [], "warnings": []}

    def verify_occurrences(self, *_args, **_kwargs):
        return []

    def verify_graphic_regions(self, *_args, **_kwargs):
        return []

    def verify_action_fidelity(self, *_args):
        return []

    def find_collateral_loss(self, *_args):
        return []

    def verify_named_supplier_scope(self, *_args):
        return []

    def verify_mapping_leaks(self, *_args):
        self.mapping_values = _args[1]
        return []

    def verify_standards_preserved(self, *_args):
        return []


def test_release_gate_requires_coverage_and_resolved_flags() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"redaction_scope": {"named_suppliers": "basis_only"}}
    pipeline.verifier = _VerificationStub()
    pipeline.pseudonymizer = SimpleNamespace(reverse_map={})
    complete_application = {
        "redaction_applied": {
            "success": True,
            "skipped": [],
            "coverage": {
                "planned_words": 2,
                "emitted_words": 2,
                "complete": True,
            },
        }
    }
    cluster = SimpleNamespace(
        cluster_id="flagged",
        entity_type=SimpleNamespace(value="basis_of_design"),
        proposed_action=ActionType.FLAG,
        variants=["Acme"],
    )

    good = pipeline._run_verification(
        "input.pdf", "output.pdf", [], [], complete_application
    )
    assert good["release_ready"] is True

    incomplete = pipeline._run_verification(
        "input.pdf",
        "output.pdf",
        [],
        [],
        {
            "redaction_applied": {
                "success": True,
                "skipped": [{"word": "Acme"}],
                "coverage": {
                    "planned_words": 2,
                    "emitted_words": 1,
                    "complete": False,
                },
            }
        },
    )
    assert incomplete["success"] is False
    assert incomplete["coverage_ok"] is False

    unresolved = pipeline._run_verification(
        "input.pdf",
        "output.pdf",
        [cluster],
        [{"cluster_id": "flagged", "action": "flag"}],
        complete_application,
    )
    assert unresolved["success"] is False
    assert unresolved["unresolved_flags"] == ["flagged"]


def test_partial_output_graphic_review_preserves_findings_for_bounded_repair() -> None:
    from unittest.mock import patch

    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {
        "detection": {"visual_identity_enabled": True},
        "safety": {"autonomous_repair_max_attempts": 1},
    }
    pipeline.verifier = _VerificationStub()
    pipeline.pseudonymizer = SimpleNamespace(reverse_map={})
    bounds = [30.6, 673.2, 91.8, 752.4]
    finding = SimpleNamespace(
        spans=[SimpleNamespace(page_number=17, image_bbox=bounds)],
        evidence={"visual_kind": "logo"},
    )
    pipeline._review_visual_identities = Mock(return_value={
        "success": False,
        "findings": [finding],
        "reviewed_pages": [17],
        "failures": [{"page": 1, "error": "Crop classification could not clear anchor_1"}],
    })
    application = {"success": True, "redaction_applied": {
        "success": True,
        "skipped": [],
        "coverage": {"planned_words": 0, "emitted_words": 0, "complete": True},
    }}
    document = SimpleNamespace()
    with patch("spec_redaction.pipeline.extract_text_with_coordinates", return_value=document):
        verification = pipeline._run_verification("input.pdf", "output.pdf", [], [], application)
    assert verification["success"] is False
    assert verification["release_ready"] is False
    assert any("incomplete on page 1" in issue for issue in verification["issues"])
    assert any("remains on page 17" in issue for issue in verification["issues"])
    assert verification["repair_diagnostics"] == [
        {"page": 17, "graphic_bbox": bounds, "kind": "logo"},
    ]

    pipeline._repair_graphic_regions = Mock(return_value={
        "success": True, "clusters": [], "decisions": [], "repair_kind": "graphic",
    })
    pipeline._run_application = Mock(return_value=application)
    pipeline._run_verification = Mock(return_value={"success": True, "release_ready": True})
    repaired = pipeline._run_autonomous_repair(
        "input.pdf", "output.pdf", document, [], [], application, verification, {},
    )
    assert len(repaired["attempts"]) == 1
    assert repaired["verification"]["release_ready"] is True
    assert pipeline._repair_graphic_regions.call_args.args[-1] == {1, 17}


def test_mapping_leak_gate_only_uses_sources_redacted_in_this_run() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"redaction_scope": {"named_suppliers": "basis_only"}}
    verifier = _VerificationStub()
    pipeline.verifier = verifier
    pipeline.pseudonymizer = SimpleNamespace(reverse_map={
        "ENTITY_OLD": "ASTM C 840",
        "ENTITY_RUN": "Acme Inc.",
    })
    cluster = SimpleNamespace(
        cluster_id="acme",
        entity_type=SimpleNamespace(value="named_supplier"),
        canonical_text="Acme Inc.",
        proposed_action=ActionType.PSEUDONYMIZE,
        variants=["Acme Inc."],
    )
    application = {
        "redaction_applied": {
            "success": True,
            "skipped": [],
            "coverage": {
                "planned_words": 1,
                "emitted_words": 1,
                "complete": True,
            },
        }
    }

    pipeline._run_verification(
        "input.pdf",
        "output.pdf",
        [cluster],
        [{"cluster_id": "acme", "action": "pseudonymize"}],
        application,
    )
    assert verifier.mapping_values == {"ENTITY_RUN": "Acme Inc."}


def test_remove_action_fidelity_catches_any_replacement_text() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "output.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Acme")
        doc.save(source)
        doc.close()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "ORG_1")
        doc.save(output)
        doc.close()

        spans = extract_text_with_coordinates(str(source)).spans
        cluster = EntityCluster(
            cluster_id="company",
            canonical_text="Acme",
            variants=["Acme"],
            entity_type=EntityType.NAMED_SUPPLIER,
            total_occurrences=1,
            pages=[1],
            proposed_action=ActionType.REMOVE,
            proposed_by=DecisionMaker.AUTO,
            confidence=1.0,
            spans=spans,
            occurrences=[spans],
        )
        issues = Verifier().verify_action_fidelity(
            str(output), [cluster], [{"cluster_id": "company", "action": "remove"}]
        )
        assert issues
        assert "ORG_1" in issues[0]


def test_remove_fidelity_ignores_neighboring_line_font_box_overlap() -> None:
    with TemporaryDirectory() as directory:
        source = Path(directory) / 'source.pdf'
        output = Path(directory) / 'output.pdf'
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 100), 'Various', fontsize=8)
            page.insert_text((72, 110), 'PRODUCTS', fontsize=8)
            document.save(source)
        spans = extract_text_with_coordinates(str(source)).spans
        target = next(span for span in spans if span.text == 'Various')
        neighbor = next(span for span in spans if span.text == 'PRODUCTS')
        assert pymupdf.Rect(target.bbox).intersects(pymupdf.Rect(neighbor.bbox))
        cluster = EntityCluster(
            cluster_id='target', canonical_text='Various', variants=['Various'],
            entity_type=EntityType.CLIENT_SPECIFIC_STANDARDS,
            total_occurrences=1, pages=[1], proposed_action=ActionType.REMOVE,
            proposed_by=DecisionMaker.AUTO, confidence=1.0,
            spans=[target], occurrences=[[target]],
        )
        decisions = [{'cluster_id': 'target', 'action': 'remove'}]
        result = Redactor().redact_document(str(source), str(output), [cluster], decisions)
        assert result['success'], result
        with pymupdf.open(output) as document:
            assert 'PRODUCTS' in document[0].get_text()
            assert 'Various' not in document[0].get_text()
        assert Verifier().verify_action_fidelity(str(output), [cluster], decisions) == []


def test_mapping_values_cannot_remain_in_output_text() -> None:
    with TemporaryDirectory() as directory:
        pdf = Path(directory) / "output.pdf"
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 100), "National Gypsum Company")
        doc.save(pdf)
        doc.close()

        issues = Verifier().verify_mapping_leaks(
            str(pdf), {"ENTITY_1": "National Gypsum Company"}
        )
        assert issues == [
            "Mapped source value remains in output: 'National Gypsum Company'"
        ]


def test_unlabeled_phone_numbers_are_detected_and_redacted() -> None:
    from spec_redaction.detection.rule_detector import RuleDetector

    with TemporaryDirectory() as directory:
        source = Path(directory) / 'source.pdf'
        output = Path(directory) / 'output.pdf'
        numbers = ['952-448-6556', '844.887.3664', '212-555-0184']
        with pymupdf.open() as document:
            page = document.new_page()
            for index, number in enumerate(numbers):
                page.insert_text((72, 100 + 24 * index), number + '.')
            document.save(source)
        findings = RuleDetector().detect(extract_text_with_coordinates(str(source)))
        phone_findings = [finding for finding in findings if finding.entity_text in numbers]
        assert {finding.entity_text for finding in phone_findings} == set(numbers)
        clusters = [
            EntityCluster(
                cluster_id=f'phone-{index}', canonical_text=finding.entity_text,
                variants=[finding.entity_text], entity_type=finding.entity_type,
                total_occurrences=1, pages=[1], proposed_action=ActionType.REMOVE,
                proposed_by=DecisionMaker.AUTO, confidence=1.0,
                spans=finding.spans, occurrences=[finding.spans],
            )
            for index, finding in enumerate(phone_findings)
        ]
        decisions = [{'cluster_id': cluster.cluster_id, 'action': 'remove'} for cluster in clusters]
        result = Redactor().redact_document(str(source), str(output), clusters, decisions)
        assert result['success'], result
        verification = Verifier()._verify_no_sensitive_patterns(extract_text_with_coordinates(str(output)))
        assert verification['success'], verification


def test_mapping_leaks_require_complete_names_not_substrings() -> None:
    verifier = Verifier()
    mapping = {
        'ENTITY_1': 'ASSE', 'ENTITY_2': 'Visio', 'ENTITY_3': 'No-',
        'ENTITY_4': 'Owner-', 'ENTITY_5': 'Loos', 'ENTITY_6': 'Tenan',
    }
    verifier._document_text = lambda path: (
        'ASSEMBLY VISION No-Load Owner-Occupied Loose TENANT'
    )
    assert verifier.verify_mapping_leaks('unused.pdf', mapping) == []
    verifier._document_text = lambda path: 'ASSE supplied components by Loos'
    issues = verifier.verify_mapping_leaks('unused.pdf', mapping)
    assert len(issues) == 2, issues
    assert any("'ASSE'" in issue for issue in issues)
    assert any("'Loos'" in issue for issue in issues)


def test_release_gate_allows_same_phrase_in_untargeted_safe_context() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "output.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Low-emitting product option")
        page.insert_text((72, 140), "Low-emitting Materials classification")
        doc.save(source)
        doc.close()

        source_doc = extract_text_with_coordinates(str(source))
        matching_spans = [
            span for span in source_doc.spans
            if span.text.casefold() == "low-emitting"
            and span.start_char < source_doc.spans[0].end_char + 100
        ]
        target_span = next(
            span for span in matching_spans if span.page_number == 1
        )
        cluster = EntityCluster(
            cluster_id="low-emitting",
            canonical_text="Low-emitting",
            variants=["Low-emitting"],
            entity_type=EntityType.NAMED_SUPPLIER,
            total_occurrences=1,
            pages=[1],
            proposed_action=ActionType.PSEUDONYMIZE,
            proposed_by=DecisionMaker.AUTO,
            confidence=0.9,
            spans=[target_span],
            occurrences=[[target_span]],
        )
        decisions = [{
            "cluster_id": "low-emitting",
            "action": "pseudonymize",
            "pseudonym": "ORG_1",
            "scope": "all",
        }]
        pseudonymizer = Pseudonymizer()
        applied = Redactor(pseudonymizer).redact_document(
            str(source), str(output), [cluster], decisions
        )
        assert applied["success"]

        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {
            "redaction_scope": {
                "named_suppliers": "basis_only",
                "named_supplier_allowlist": [],
            }
        }
        pipeline.verifier = Verifier()
        pipeline.pseudonymizer = pseudonymizer
        result = pipeline._run_verification(
            str(source), str(output), [cluster], decisions,
            {"redaction_applied": applied},
        )
        assert result["success"], result["issues"]


def test_standard_references_survive_misclassified_automated_findings() -> None:
    from spec_redaction.models.finding import Finding
    from spec_redaction.policy.engine import PolicyEngine
    from spec_redaction.detection.rule_detector import RuleDetector
    from spec_redaction.policy.engine import STANDARD_PATTERN

    assert STANDARD_PATTERN.search('FM Global approved product') is None
    assert STANDARD_PATTERN.search('UL Solutions contact information') is None
    assert STANDARD_PATTERN.search('ASTM C840@vendor.com') is None
    assert STANDARD_PATTERN.search('ASSE 1019')
    assert STANDARD_PATTERN.search('ASME B16.5')
    assert STANDARD_PATTERN.search('ANSI/BHMA A156.1')

    with TemporaryDirectory() as directory:
        source = Path(directory) / 'source.pdf'
        output = Path(directory) / 'output.pdf'
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 100), 'Acme ASTM C 840')
            page.insert_text((72, 125), 'UL 61010A-1')
            document.save(source)
        document = extract_text_with_coordinates(str(source))
        incorrect = Finding(
            entity_text='Acme ASTM C 840', entity_type=EntityType.NAMED_SUPPLIER,
            source=DetectionSource.LLM, confidence=0.9, llm_action=ActionType.REMOVE,
            spans=[span for span in document.spans if span.bbox[1] < 110],
        )
        findings = PolicyEngine.preserve_standard_references(
            [incorrect], RuleDetector()._get_full_text(document), document.spans
        )
        assert any(finding.entity_text == 'Acme' for finding in findings)
        assert all('ASTM' not in finding.entity_text for finding in findings if finding.learned_action != 'keep')
        clusters = [EntityCluster(
            cluster_id=f'item-{index}', canonical_text=finding.entity_text,
            variants=[finding.entity_text], entity_type=finding.entity_type,
            total_occurrences=1, pages=[1],
            proposed_action=ActionType.KEEP if finding.learned_action == 'keep' else ActionType.REMOVE,
            proposed_by=DecisionMaker.AUTO, confidence=1.0,
            spans=finding.spans, occurrences=finding.occurrences,
        ) for index, finding in enumerate(findings)]
        decisions = [{'cluster_id': cluster.cluster_id, 'action': cluster.proposed_action.value} for cluster in clusters]
        result = Redactor().redact_document(str(source), str(output), clusters, decisions)
        assert result['success'], result
        with pymupdf.open(output) as document:
            text = document[0].get_text()
            assert 'Acme' not in text
            assert 'ASTM C 840' in text and 'UL 61010A-1' in text
        assert Verifier().verify_standards_preserved(str(source), str(output), clusters, decisions) == []


def test_standard_reference_continuation_does_not_consume_numbered_citation() -> None:
    from spec_redaction.policy.engine import standard_reference_matches

    references = list(standard_reference_matches(
        "Section 19, \n2.\nSection 26, Aggregate Bases.\n"
        "3.\nSection 68, Subsurface Drains."
    ))
    assert [" ".join(match.group().split()) for match in references] == [
        "Section 19", "Section 26", "Section 68",
    ]
    assert [" ".join(match.group().split()) for match in standard_reference_matches(
        "Sections 17,\n19 and 26."
    )] == ["Sections 17, 19 and 26"]

    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        output = Path(directory) / "output.pdf"
        damaged = Path(directory) / "damaged.pdf"
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 100), "1.\nSection 19, Acme.\n2.\nSection 26, Aggregate Bases.")
            document.save(source)
        target = [
            span for span in extract_text_with_coordinates(str(source)).spans
            if span.text == "Acme."
        ]
        assert target
        cluster = EntityCluster(
            cluster_id="supplier", canonical_text="Acme.", variants=["Acme."],
            entity_type=EntityType.NAMED_SUPPLIER, total_occurrences=1, pages=[1],
            proposed_action=ActionType.REMOVE, proposed_by=DecisionMaker.AUTO,
            confidence=1.0, spans=target, occurrences=[target],
        )
        decisions = [{"cluster_id": "supplier", "action": "remove", "decision_maker": "auto"}]
        applied = Redactor().redact_document(str(source), str(output), [cluster], decisions)
        assert applied["success"], applied
        verifier = Verifier()
        assert verifier.verify_standards_preserved(str(source), str(output), [cluster], decisions) == []
        with pymupdf.open(output) as document:
            page = document[0]
            assert "Acme" not in page.get_text()
            for rectangle in page.search_for("19"):
                page.add_redact_annot(rectangle)
            page.apply_redactions()
            document.save(damaged)
        issues = verifier.verify_standards_preserved(str(source), str(damaged), [cluster], decisions)
        assert any("section 19" in issue for issue in issues), issues


def test_standards_gate_blocks_automated_loss_but_allows_explicit_human_choice() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "output.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "ASTM C 840")
        doc.save(source)
        doc.close()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "ENTITY_1")
        doc.save(output)
        doc.close()

        spans = extract_text_with_coordinates(str(source)).spans
        cluster = EntityCluster(
            cluster_id="standard",
            canonical_text="ASTM C 840",
            variants=["ASTM C 840"],
            entity_type=EntityType.ASTM_ANSI_REFERENCES,
            total_occurrences=1,
            pages=[1],
            proposed_action=ActionType.KEEP,
            proposed_by=DecisionMaker.AUTO,
            confidence=0.99,
            spans=spans,
            occurrences=[spans],
        )
        verifier = Verifier()
        automatic = verifier.verify_standards_preserved(
            str(source),
            str(output),
            [cluster],
            [{"cluster_id": "standard", "action": "pseudonymize", "decision_maker": "auto"}],
        )
        assert automatic and "astm c 840" in automatic[0], automatic

        human_approved = verifier.verify_standards_preserved(
            str(source),
            str(output),
            [cluster],
            [{"cluster_id": "standard", "action": "pseudonymize", "decision_maker": "human"}],
        )
        assert human_approved == []


if __name__ == "__main__":
    test_startup_rejects_policy_flag_without_autonomous_fallback()
    test_flag_resolution_uses_explicit_policy_fallback()
    test_llm_flag_uses_concrete_policy_action_before_fallback()
    test_every_policy_flag_has_a_configured_autonomous_action()
    test_autonomous_review_resolves_auto_eligible_date_flags()
    test_autonomous_verification_repairs_before_quarantine()
    test_autonomous_verification_repair_is_bounded()
    test_llm_repair_review_receives_document_context()
    test_semantic_repair_relocates_all_occurrences_and_preserves_safe_text()
    test_semantic_repair_rejects_low_confidence_keep()
    test_semantic_repair_rejects_incomplete_llm_review()
    test_semantic_repair_rejects_keep_for_sensitive_policy_type()
    test_semantic_repair_preserves_human_overrides()
    test_blackout_overrides_replacements_but_preserves_keep_and_mapping()
    test_blackout_does_not_teach_remove_in_place_of_semantic_action()
    test_blackout_review_does_not_allocate_pseudonyms()
    test_blackout_semantic_repair_does_not_restore_replacements()
    test_blackout_rejects_hitl_at_pipeline_boundary()
    test_queue_respects_always_review_configuration()
    test_release_gate_requires_coverage_and_resolved_flags()
    test_mapping_leak_gate_only_uses_sources_redacted_in_this_run()
    test_remove_action_fidelity_catches_any_replacement_text()
    test_remove_fidelity_ignores_neighboring_line_font_box_overlap()
    test_mapping_values_cannot_remain_in_output_text()
    test_unlabeled_phone_numbers_are_detected_and_redacted()
    test_mapping_leaks_require_complete_names_not_substrings()
    test_release_gate_allows_same_phrase_in_untargeted_safe_context()
    test_standard_references_survive_misclassified_automated_findings()
    test_standards_gate_blocks_automated_loss_but_allows_explicit_human_choice()
    print("All flag fallback and release gate checks passed.")
