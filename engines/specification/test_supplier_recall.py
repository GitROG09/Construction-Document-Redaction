"""Regression checks for named supplier and branded product recall."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from spec_redaction.detection.rule_detector import RuleDetector
from spec_redaction.detection.supplier_candidates import candidate_matches
from spec_redaction.ingestion.extractor import extract_text_with_coordinates
from spec_redaction.llm.hardening import build_prompt
from spec_redaction.llm.client import LLMEntityDetector
from spec_redaction.detection.llm_detector import LLMDetector
from spec_redaction.clustering.clusterer import EntityClusterer
from spec_redaction.models.enums import ActionType, DetectionSource, EntityType
from spec_redaction.models.enums import DecisionMaker
from spec_redaction.models.finding import Finding
from spec_redaction.models.cluster import EntityCluster
from spec_redaction.apply.redactor import Redactor
from spec_redaction.pseudonymize.mapper import Pseudonymizer
from spec_redaction.verify.verifier import Verifier
from spec_redaction.policy.engine import PolicyEngine
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.review.queue import ReviewQueue
from spec_redaction.verify.verifier import Verifier


def _pdf(path: Path, lines: list[str]) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 90
    for line in lines:
        page.insert_text((72, y), line)
        y += 20
    doc.save(path)
    doc.close()


def test_manufacturer_option_line_emits_company_and_product_findings() -> None:
    with TemporaryDirectory() as directory:
        rules = Path(directory) / "rules.yaml"
        rules.write_text("{}", encoding="utf-8")
        pdf = Path(directory) / "options.pdf"
        _pdf(pdf, [
            "Manufacturers:",
            "b. Custom Building Products; Wonderboard.",
            "PART 3 - EXECUTION",
            "c. Unrelated Company; Product Name.",
        ])

        document = extract_text_with_coordinates(str(pdf))
        findings = RuleDetector(str(rules), rule_confidence=0.95).detect(document)
        options = [
            finding
            for finding in findings
            if finding.reason == "Company/product found in a manufacturer options list"
        ]

        assert [(finding.entity_text, finding.confidence) for finding in options] == [
            ("Custom Building Products", 0.95),
            ("Wonderboard", 0.95),
        ]
        assert [finding.entity_type for finding in options] == ["named_supplier", "basis_of_design"]


def test_detection_sweeps_legal_trademark_profile_and_considered_candidates() -> None:
    class DetectorStub:
        failures = []
        considered_but_kept = [{"entity_text": "FinPan"}]
        entity_detector = None

        def selfcheck(self) -> bool:
            return True

        def detect(self, _document) -> list:
            return []

    DetectorStub.entity_detector = DetectorStub()

    class ProfilerStub:
        def profile(self, _document) -> dict:
            return {
                "entities": [],
                "product_to_company": [
                    {"company": "CertainTeed, Inc.", "product": "DensShield Tile Backer"}
                ],
            }

    class AliasPropagatorStub:
        def propagate(self, _document, _profile) -> list:
            return []

    with TemporaryDirectory() as directory:
        root = Path(directory)
        rules = root / "rules.yaml"
        rules.write_text("{}", encoding="utf-8")
        pdf = root / "names.pdf"
        _pdf(pdf, [
            "CertainTeed, Inc. offers DensShield Tile Backer.",
            "FinPan shower systems are available.",
        ])
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.rule_detector = RuleDetector(str(rules))
        pipeline.profiler = ProfilerStub()
        pipeline.llm_detector = DetectorStub()
        pipeline.alias_propagator = AliasPropagatorStub()
        pipeline.settings_config = {
            "detection": {"confidence_threshold_auto_apply": 0.9}
        }
        pipeline.policy_engine = PolicyEngine(
            "configs/policy.yaml",
            "configs/rules.yaml",
            "configs/settings.yaml",
        )

        result = pipeline._run_detection(
            extract_text_with_coordinates(str(pdf))
        )
        candidates = [
            finding for finding in result["findings"]
            if finding.reason == "Uncovered organization/trademark candidate"
        ]

        candidate_names = {finding.entity_text for finding in candidates}
        assert "CertainTeed, Inc." in candidate_names
        assert "DensShield Tile Backer" in candidate_names
        assert "FinPan" in candidate_names
        assert all(finding.llm_action == "flag" for finding in candidates)
        assert result["uncovered_candidate_count"] == len(candidates)

        policy_result = pipeline._run_policy_application(result["findings"])
        clusters = EntityClusterer().cluster_findings(
            policy_result["combined_findings"]
        )
        tiers = ReviewQueue(pipeline.policy_engine).build_review_queue(clusters)
        review_names = {
            cluster.canonical_text
            for cluster in tiers["review"]
            if cluster.entity_type.value == "named_supplier"
        }
        assert {"CertainTeed, Inc.", "DensShield Tile Backer", "FinPan"} <= review_names


def test_all_named_verifier_catches_remaining_legal_and_trademark_names() -> None:
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        output = Path(directory) / "output.pdf"
        _pdf(source, ["CertainTeed, Inc."])
        _pdf(output, ["CertainTeed, Inc."])

        issues = Verifier().verify_named_supplier_scope(
            str(source), str(output), "all_named", [], []
        )

        assert len(issues) == 1
        assert any("CertainTeed, Inc." in issue for issue in issues)
        assert [match.group() for match in candidate_matches("FinPan® shower system")] == [
            "FinPan®"
        ]


def test_trademark_candidates_exclude_instruction_prefixes() -> None:
    cases = [
        ("Place the Preprufe® 300R Plus membrane", ["Preprufe®"]),
        ("transfer hinges with Molex™ standardized connectors", ["Molex™"]),
        ("Furnish with Molex™ standardized connectors", ["Molex™"]),
        ("include dual adhesive ZipLap™ seam technology", ["ZipLap™"]),
        ("Apply a 7 inch piece of DuPont™ StraightFlash™", ["DuPont™", "StraightFlash™"]),
        ("SwellSeal®WA or Preprufe® Hydrophilic Sealant", ["SwellSeal®", "Preprufe®"]),
        ("Great Shield™ wall system and ecorock® boards", ["Great Shield™", "ecorock®"]),
    ]
    for text, expected in cases:
        matches = candidate_matches(text)
        assert [match.group() for match in matches] == expected
        assert all(text[match.start():match.end()] == match.group() for match in matches)


def test_basis_only_scope_skips_global_supplier_candidate_sweep() -> None:
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        output = Path(directory) / "output.pdf"
        _pdf(source, ["CertainTeed, Inc."])
        _pdf(output, ["CertainTeed, Inc."])

        issues = Verifier().verify_named_supplier_scope(
            str(source), str(output), "basis_only", [], []
        )

        assert issues == []


def test_llm_prompt_does_not_exempt_alternative_supplier_names() -> None:
    prompt = build_prompt(
        {"named_supplier": "Named suppliers"},
        "Products",
        "FinPan or comparable products",
    )

    assert "Never keep a name because several alternatives are listed" in prompt
    assert "generic list of alternatives may be kept" not in prompt


def test_technical_terms_are_not_proper_name_candidates() -> None:
    from spec_redaction.detection.supplier_candidates import looks_like_proper_name

    for value in (
        "ASTM C 840",
        "Vapor Retarder",
        "Regional Materials",
        "Thermal Insulation",
        "Product Specific Type III Environmental Product Declaration (EPD)",
        "Greenguard Gold",
        "SCS Indoor Advantage Gold",
        "LEED Submittals",
    ):
        assert not looks_like_proper_name(value), value
    assert looks_like_proper_name("FinPan®")
    assert looks_like_proper_name("FinPan, Inc.")


def test_explicit_keep_protects_candidates_from_weak_sweep_sources() -> None:
    with TemporaryDirectory() as directory:
        rules = Path(directory) / "rules.yaml"
        rules.write_text("{}", encoding="utf-8")
        pdf = Path(directory) / "technical.pdf"
        _pdf(pdf, [
            "ASTM C 840 Thermal Insulation",
            "Regional Materials and Vapor Retarder",
            "FinPan, Inc.",
        ])
        document = extract_text_with_coordinates(str(pdf))
        detector = RuleDetector(str(rules))
        full_text = detector._get_full_text(document)
        keep_spans = detector._find_spans_for_text_range(
            document, full_text.index("ASTM"), full_text.index("FinPan")
        )
        keep = Finding(
            entity_text="ASTM C 840 Thermal Insulation Regional Materials Vapor Retarder",
            entity_type=EntityType.ASTM_ANSI_REFERENCES,
            source=DetectionSource.LLM,
            confidence=0.95,
            recommended_action=ActionType.KEEP,
            spans=keep_spans,
        )
        uncovered = detector.detect_uncovered_candidates(
            document,
            [],
            considered_but_kept=[
                {"entity_text": "ASTM C 840"},
                {"entity_text": "Thermal Insulation"},
                {"entity_text": "Regional Materials"},
                {"entity_text": "Vapor Retarder"},
            ],
            explicit_keep=[keep],
        )
        assert [finding.entity_text for finding in uncovered] == ["FinPan, Inc."]


def test_supplier_candidates_do_not_extract_suffixes_of_technical_values() -> None:
    from spec_redaction.detection.supplier_candidates import unexplained_candidates
    from spec_redaction.detection.identity import literal_name_pattern
    import re

    text = "\n".join([
        "Closer 4040XP-DEL-EDA 689",
        "Closer 4040-XP-DEL-EDA 689",
        "CoreClad-A: 0.040 in thick 3003H14 Aluminum sheet",
        "Comply with CBC Section 11B-302, and ADAAG requirements",
        "Mount in accordance with CBC Section 11B-603.5.",
        "Use those specified in UL 486A-486B.",
        "CBC Sections 11B-502.1 through 11B-502.2",
        "CBC Sections 11B-502.6 through 11B-502.8",
        "CBC Sections 11B-705.1.1 and 11B-705.1.2.5",
        "PanelBrandX",
    ])
    candidates = unexplained_candidates(text)
    fragments = {"XP-DEL-EDA", "H14 Aluminum", "B-302", "B-603.5.", "A-486B.",
                 "B-502.1", "B-502.2", "B-502.6", "B-502.8", "B-705.1.1", "B-705.1.2.5"}
    values = {candidate["text"] for candidate in candidates}
    assert not values & fragments, values
    assert "PanelBrandX" in values
    assert all(re.search(literal_name_pattern(candidate["text"]), text, re.I) for candidate in candidates)


def test_supplier_verification_limits_semantic_keep_to_approved_word_locations() -> None:
    from spec_redaction.detection.supplier_candidates import candidate_matches

    candidate = "Contracting Company"
    assert candidate_matches(candidate)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        output = Path(directory) / "output.pdf"
        lines = [candidate, "Acme Construction LLC", candidate]
        _pdf(source, lines)
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for position, line in enumerate(lines):
                page.insert_text((72.009, 90.009 + position * 20), line)
            pdf.save(output)
        document = extract_text_with_coordinates(str(source))
        generic_spans = [span for span in document.spans if span.text in {"Contracting", "Company"}]
        verifier = Verifier()
        for all_occurrences in (False, True):
            spans = generic_spans if all_occurrences else generic_spans[:2]
            cluster = EntityCluster(
                cluster_id="generic", canonical_text=candidate, variants=[candidate],
                entity_type=EntityType.MATERIALS_PRODUCTS, total_occurrences=2 if all_occurrences else 1,
                pages=[1], spans=spans, confidence=0.9,
                proposed_action=ActionType.KEEP, policy_action=ActionType.KEEP, llm_action=ActionType.KEEP,
            )
            decisions = [{"cluster_id": "generic", "action": "keep"}]
            issues = verifier.verify_named_supplier_scope(str(source), str(output), "all_named", [cluster], decisions)
            assert any("Acme Construction LLC" in issue for issue in issues), issues
            assert any(candidate in issue for issue in issues) == (not all_occurrences), issues

        incompatible = cluster.model_copy(update={"policy_action": ActionType.PSEUDONYMIZE})
        issues = verifier.verify_named_supplier_scope(str(source), str(output), "all_named", [incompatible], decisions)
        assert any(candidate in issue for issue in issues), issues
        independent = cluster.model_copy(update={
            "cluster_id": "sensitive", "entity_type": EntityType.NAMED_SUPPLIER,
            "proposed_action": ActionType.REMOVE, "policy_action": ActionType.PSEUDONYMIZE,
            "llm_action": ActionType.REMOVE, "spans": generic_spans[:2],
        })
        issues = verifier.verify_named_supplier_scope(
            str(source), str(output), "all_named", [cluster, independent],
            decisions + [{"cluster_id": "sensitive", "action": "remove"}],
        )
        assert any(candidate in issue for issue in issues), issues


def test_detection_pipeline_passes_high_confidence_keep_to_candidate_sweep() -> None:
    class DetectorStub:
        failures = []
        considered_but_kept = [{"entity_text": "ASTM C 840"}]
        entity_detector = None

        def selfcheck(self) -> bool:
            return True

        def detect(self, _document) -> list:
            return [keep_finding]

    class ProfilerStub:
        def profile(self, _document) -> dict:
            return {"entities": [], "product_to_company": []}

    class AliasPropagatorStub:
        def propagate(self, _document, _profile) -> list:
            return []

    with TemporaryDirectory() as directory:
        rules = Path(directory) / "rules.yaml"
        rules.write_text("{}", encoding="utf-8")
        pdf = Path(directory) / "standard.pdf"
        _pdf(pdf, ["ASTM C 840"])
        document = extract_text_with_coordinates(str(pdf))
        keep_finding = Finding(
            entity_text="ASTM C 840",
            entity_type=EntityType.ASTM_ANSI_REFERENCES,
            source=DetectionSource.LLM,
            confidence=0.95,
            recommended_action=ActionType.KEEP,
            llm_action=ActionType.KEEP,
            spans=document.spans,
        )
        detector_stub = DetectorStub()
        detector_stub.entity_detector = detector_stub
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.rule_detector = RuleDetector(str(rules))
        pipeline.profiler = ProfilerStub()
        pipeline.llm_detector = detector_stub
        pipeline.alias_propagator = AliasPropagatorStub()
        pipeline.settings_config = {
            "detection": {"confidence_threshold_auto_apply": 0.9}
        }
        pipeline.policy_engine = PolicyEngine(
            "configs/policy.yaml",
            "configs/rules.yaml",
            "configs/settings.yaml",
        )

        result = pipeline._run_detection(document)
        assert result["success"]
        assert result["uncovered_candidate_count"] == 0
        assert not any(
            finding.entity_type == EntityType.NAMED_SUPPLIER
            and finding.entity_text == "ASTM C 840"
            for finding in result["findings"]
        )


def test_considered_but_kept_survives_llm_cache_hits() -> None:
    class ClientStub:
        deployment_name = "test-deployment"

        def __init__(self, response):
            self.response = response
            self.calls = 0

        def call_with_retries(self, *_args):
            self.calls += 1
            return self.response

    response = {
        "entities": [],
        "considered_but_kept": [{"entity_text": "ASTM C 840"}],
    }
    with TemporaryDirectory() as directory:
        first_client = ClientStub(response)
        first = LLMEntityDetector(
            first_client,
            {"entity_types": {"named_supplier": {"action": "pseudonymize"}}},
            cache_dir=directory,
        )
        first.detect_entities_in_section(
            "ASTM C 840", {"number": "test", "title": "Test"}
        )
        assert first.considered_but_kept == [
            {"entity_text": "ASTM C 840", "_considered": True}
        ]

        cache_client = ClientStub(response)
        cached = LLMEntityDetector(
            cache_client,
            {"entity_types": {"named_supplier": {"action": "pseudonymize"}}},
            cache_dir=directory,
        )
        cached.detect_entities_in_section(
            "ASTM C 840", {"number": "test", "title": "Test"}
        )
        assert cache_client.calls == 0
        assert cached.considered_but_kept == first.considered_but_kept


def test_standard_ranges_code_citations_and_drawing_indexes_are_protected() -> None:
    import re

    references = [
        ("CBC Figures 11B-502.2 through 11B-502.3.3", ["11B-502.2", "11B-502.3.3"]),
        ("CBC Sections 11B-502.6 through 11B-502.8", ["11B-502.6", "11B-502.8"]),
        ("ASTM C 1396/C 1396M-17", ["ASTM C 1396/C 1396M-17"]),
        ("ISTM Standard 123.4", ["ISTM Standard 123.4"]),
        ("IBC Section 1607.1", ["1607.1"]),
        ("NFPA 13, 14 and 20", ["NFPA 13", "14", "20"]),
        ("ISO/IEC 17025:2017", ["ISO/IEC 17025:2017"]),
        ("See Drawings A-101 and S-201.", ["A-101", "S-201"]),
        ("See Detail 3/A-501 and Table 11B-208.2.", ["3/A-501", "11B-208.2"]),
        ("See Sections 07 92 00 and 09 91 23.", ["07 92 00", "09 91 23"]),
        ("DRAWING INDEX\nA0.01 COVER SHEET\nS2.01 FRAMING PLAN", ["DRAWING INDEX", "A0.01", "S2.01"]),
    ]
    with TemporaryDirectory() as directory:
        source = Path(directory) / "references.pdf"
        _pdf(
            source, ["ABC-123 PRIVATE PROJECT"]
            + [line for text, _values in references for line in text.splitlines()]
            + ["Project Number: 17-024", "DEF-456 PRIVATE PROJECT", "Acme Construction LLC"],
        )
        document = extract_text_with_coordinates(str(source))
        detector = RuleDetector("configs/rules.yaml")
        text = detector._get_full_text(document)
        finding = Finding(
            entity_text=text, entity_type=EntityType.PROJECT_NUMBER,
            source=DetectionSource.RULE, confidence=0.99,
            spans=document.spans, occurrences=[document.spans],
            learned_action=ActionType.PSEUDONYMIZE,
        )
        protected = PolicyEngine.preserve_standard_references([finding], text, document.spans)
        keep_keys = {(span.page_number, span.start_char) for result in protected
                     if result.learned_action == ActionType.KEEP for span in result.spans}
        target_keys = {(span.page_number, span.start_char) for result in protected
                       if result.learned_action != ActionType.KEEP for span in result.spans}
        for _reference, values in references:
            for value in values:
                for match in re.finditer(re.escape(value), text):
                    spans = detector._find_spans_for_text_range(document, match.start(), match.end())
                    keys = {(span.page_number, span.start_char) for span in spans}
                    assert keys and keys <= keep_keys, value
                    assert not keys & target_keys, value
        for sensitive in ("17-024", "ABC-123", "DEF-456", "Acme Construction LLC"):
            start = text.index(sensitive)
            keys = {(span.page_number, span.start_char) for span in detector._find_spans_for_text_range(
                document, start, start + len(sensitive))}
            assert keys <= target_keys and not keys & keep_keys, sensitive


def test_actual_page_450_preserves_cbc_ranges_in_normal_and_blackout_output() -> None:
    import re
    from unittest import SkipTest

    original = Path(__file__).parent / "data/input/ACLS PG1 100% DD Specifications.pdf"
    if not original.is_file():
        raise SkipTest("The optional real specification PDF is not distributed with the code")
    values = ["11B-502.2", "11B-502.3.3", "11B-502.6", "11B-502.8"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "page450.pdf"
        with pymupdf.open(original) as complete, pymupdf.open() as pdf:
            pdf.insert_pdf(complete, from_page=449, to_page=449)
            pdf[0].insert_text((72, 14), "Project Number: PRIVATE-914", fontsize=9)
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        detector = RuleDetector("configs/rules.yaml")
        text = detector._get_full_text(document)
        findings = []
        for value in values + ["PRIVATE-914"]:
            matches = list(re.finditer(re.escape(value), text))
            assert matches, value
            for match in matches:
                spans = detector._find_spans_for_text_range(document, match.start(), match.end())
                findings.append(Finding(
                    entity_text=value, entity_type=EntityType.PROJECT_NUMBER,
                    source=DetectionSource.RULE, confidence=0.99,
                    spans=spans, occurrences=[spans], learned_action=ActionType.PSEUDONYMIZE,
                ))
        protected = PolicyEngine.preserve_standard_references(findings, text, document.spans)
        policy = PolicyEngine("configs/policy.yaml", "configs/rules.yaml", "configs/settings.yaml")
        for finding in protected:
            finding.recommended_action = policy.get_action_for_finding(finding)
            finding.policy_action = policy.get_default_action(finding.entity_type)
        clusters = EntityClusterer().cluster_findings(protected)
        verifier = Verifier()
        for blackout in (False, True):
            mapper = Pseudonymizer()
            decisions = [{
                "cluster_id": cluster.cluster_id,
                "action": "keep" if cluster.proposed_action == ActionType.KEEP else "remove" if blackout else "pseudonymize",
                "decision_maker": "llm_autonomous",
            } for cluster in clusters]
            output = root / ("blackout.pdf" if blackout else "normal.pdf")
            result = Redactor(mapper).redact_document(str(source), str(output), clusters, decisions)
            assert result["success"], result
            output_text = verifier._document_text(str(output))
            assert all(value in output_text for value in values), output_text
            assert "PRIVATE-914" not in output_text
            assert not verifier.verify_standards_preserved(str(source), str(output), clusters, decisions)
            assert set(mapper.reverse_map.values()) == (set() if blackout else {"PRIVATE-914"})

        damaged = root / "damaged.pdf"
        with pymupdf.open(source) as pdf:
            for rect in pdf[0].search_for("11B-502.8"):
                pdf[0].add_redact_annot(rect)
            pdf[0].apply_redactions()
            pdf.save(damaged, clean=False)
        assert any("11b-502.8" in issue for issue in verifier.verify_standards_preserved(
            str(source), str(damaged), [], []))


def test_redaction_preserves_standards_and_removes_supplier_name() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        rules = root / "rules.yaml"
        rules.write_text("{}", encoding="utf-8")
        source = root / "source.pdf"
        output = root / "redacted.pdf"
        technical_lines = [
            "ASTM C 840",
            "ASTM D 3273",
            "ANSI A118.9",
            "Thermal Insulation",
        ]
        _pdf(source, [*technical_lines, "FinPan, Inc."])
        document = extract_text_with_coordinates(str(source))
        detector = RuleDetector(str(rules))
        text = detector._get_full_text(document)
        keep_occurrences = [
            detector._find_spans_for_text_range(
                document, text.index(line), text.index(line) + len(line)
            )
            for line in technical_lines
        ]
        supplier_occurrence = detector._find_spans_for_text_range(
            document,
            text.index("FinPan, Inc."),
            text.index("FinPan, Inc.") + len("FinPan, Inc."),
        )
        keep_spans = [span for occurrence in keep_occurrences for span in occurrence]
        clusters = [
            EntityCluster(
                cluster_id="technical-content",
                canonical_text="Construction standards and section terms",
                variants=technical_lines,
                entity_type=EntityType.ASTM_ANSI_REFERENCES,
                total_occurrences=len(keep_occurrences),
                pages=[1],
                proposed_action=ActionType.KEEP,
                proposed_by=DecisionMaker.AUTO,
                confidence=1.0,
                spans=keep_spans,
                occurrences=keep_occurrences,
            ),
            EntityCluster(
                cluster_id="supplier",
                canonical_text="FinPan, Inc.",
                variants=["FinPan, Inc."],
                entity_type=EntityType.NAMED_SUPPLIER,
                total_occurrences=1,
                pages=[1],
                proposed_action=ActionType.REMOVE,
                proposed_by=DecisionMaker.AUTO,
                confidence=1.0,
                spans=supplier_occurrence,
                occurrences=[supplier_occurrence],
            ),
        ]
        decisions = [
            {"cluster_id": "technical-content", "action": "keep"},
            {"cluster_id": "supplier", "action": "remove"},
        ]
        result = Redactor(Pseudonymizer()).redact_document(
            str(source), str(output), clusters, decisions
        )
        assert result["success"]
        output_text = Verifier._document_text(str(output))
        normalized = " ".join(output_text.split())
        for line in technical_lines:
            assert line in normalized
        assert "FinPan" not in output_text


def test_part_number_llm_misclassification_is_forced_to_keep() -> None:
    class ClientStub:
        deployment_name = "test-deployment"

        def call_with_retries(self, *_args):
            return {
                "entities": [
                    {
                        "entity_text": "Zoll",
                        "entity_type": "named_supplier",
                        "recommended_action": "pseudonymize",
                        "confidence": "high",
                        "basis": "identifies_vendor",
                        "reason": "Manufacturer name",
                        "profile_entity_id": "org_zoll",
                    },
                    {
                        "entity_text": "Part #8000-0814",
                        "entity_type": "named_supplier",
                        "recommended_action": "pseudonymize",
                        "confidence": "high",
                        "basis": "identifies_vendor",
                        "reason": "Misclassified part identifier",
                        "profile_entity_id": "org_zoll",
                    },
                    {
                        "entity_text": "Part #8000-0855",
                        "entity_type": "named_supplier",
                        "recommended_action": "pseudonymize",
                        "confidence": "high",
                        "basis": "identifies_vendor",
                        "reason": "Misclassified part identifier",
                        "profile_entity_id": "org_zoll",
                    },
                ],
                "considered_but_kept": [],
            }

    policy = {
        "entity_types": {
            "named_supplier": {
                "action": "pseudonymize",
                "description": "Named supplier",
            },
            "materials_products": {
                "action": "keep",
                "description": "Technical material and product details",
            },
        }
    }
    with TemporaryDirectory() as directory:
        source = Path(directory) / "cabinet.pdf"
        _pdf(source, [
            "Manufacturer: Zoll; Part #8000-0814",
            "Manufacturer: Zoll; Part #8000-0855",
        ])
        document = extract_text_with_coordinates(str(source))
        entity_detector = LLMEntityDetector(
            ClientStub(), policy, cache_dir=directory
        )
        output = entity_detector.detect_entities_in_section(
            "Manufacturer: Zoll; Part #8000-0814\n"
            "Manufacturer: Zoll; Part #8000-0855",
            {"number": "page 2", "title": "Cabinet"},
        )
        parts = [
            entity for entity in output
            if entity["entity_text"].startswith("Part #")
        ]
        assert {part["entity_text"] for part in parts} == {
            "Part #8000-0814",
            "Part #8000-0855",
        }
        for part in parts:
            assert part["entity_type"] == "materials_products"
            assert part["recommended_action"] == "keep"
            assert part["basis"] == "not_sensitive"
            assert part["profile_entity_id"] is None

        detector = LLMDetector.__new__(LLMDetector)
        policy_engine = PolicyEngine(
            "configs/policy.yaml",
            "configs/rules.yaml",
            "configs/settings.yaml",
        )
        for part in parts:
            finding = detector._convert_to_finding(part, document)
            assert finding is not None
            assert finding.entity_type == EntityType.MATERIALS_PRODUCTS
            assert finding.llm_action == ActionType.KEEP
            assert finding.entity_id is None
            assert policy_engine.get_action_for_finding(finding) == ActionType.KEEP


if __name__ == "__main__":
    test_manufacturer_option_line_emits_company_and_product_findings()
    test_detection_sweeps_legal_trademark_profile_and_considered_candidates()
    test_all_named_verifier_catches_remaining_legal_and_trademark_names()
    test_basis_only_scope_skips_global_supplier_candidate_sweep()
    test_llm_prompt_does_not_exempt_alternative_supplier_names()
    test_technical_terms_are_not_proper_name_candidates()
    test_explicit_keep_protects_candidates_from_weak_sweep_sources()
    test_detection_pipeline_passes_high_confidence_keep_to_candidate_sweep()
    test_considered_but_kept_survives_llm_cache_hits()
    test_redaction_preserves_standards_and_removes_supplier_name()
    test_part_number_llm_misclassification_is_forced_to_keep()
    print("All supplier recall regression checks passed.")
