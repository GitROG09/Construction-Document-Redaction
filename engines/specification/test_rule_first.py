"""Regression tests for rule-first detection and learned candidate routing."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from spec_redaction.detection.lexicon import LearnedLexicon
from spec_redaction.detection.rule_detector import RuleDetector
from spec_redaction.detection.supplier_candidates import (
    candidate_route,
    site_location_candidates,
    unexplained_candidates,
)
from spec_redaction.models.document import Document, Span
from spec_redaction.models.enums import ActionType, DetectionSource, EntityType
from spec_redaction.models.finding import Finding
from spec_redaction.models.cluster import EntityCluster
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.policy.engine import PolicyEngine

ROOT = Path(__file__).parent


def test_pseudonym_csv_is_document_specific_and_preserves_global_history() -> None:
    import csv
    import json
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.review.candidates import PseudonymCSVReport

    with TemporaryDirectory() as directory:
        root = Path(directory)
        mapping_path = root / "mapping.json"
        mapper = Pseudonymizer(
            mapping_file_path=str(mapping_path), labels={"named_supplier": "ORG"},
        )
        mapper.get_pseudonym("Unrelated Historical LLC", EntityType.NAMED_SUPPLIER)
        pseudonym = mapper.get_pseudonym(
            'Acme, "Construction" LLC', EntityType.NAMED_SUPPLIER, "shared-acme",
        )
        original_mapping = mapping_path.read_bytes()
        cluster = EntityCluster(
            cluster_id="supplier", canonical_text="ACME", variants=["ACME", 'Acme, "Construction" LLC'],
            entity_id="shared-acme", entity_type=EntityType.NAMED_SUPPLIER,
            confidence=0.9, proposed_action=ActionType.PSEUDONYMIZE,
            total_occurrences=2, pages=[1, 2],
        )
        for document_name in ("first.pdf", "second.pdf"):
            path = root / f"{document_name}.csv"
            report = PseudonymCSVReport(
                path, input_pdf=document_name, output_pdf=f"redacted_{document_name}",
                run_id=document_name, mode="autonomous", operation="process_document",
            )
            report.write(status="in_progress")
            with path.open(encoding="utf-8-sig", newline="") as handle:
                assert list(csv.DictReader(handle)) == []
            report.begin_application()
            for page in (1, 2, 1):
                report.record_mapping(
                    cluster, pseudonym, page,
                    original_identity=mapper.get_real_name(pseudonym),
                )
            report.write(status="completed")
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == 1
            row = rows[0]
            assert row["pseudonym"] == pseudonym
            assert row["original_identity"] == 'Acme, "Construction" LLC'
            assert row["document_text"] == "ACME"
            assert row["entity_id"] == "shared-acme" and row["entity_type"] == "named_supplier"
            assert row["pages"] == "1;2" and row["cluster_ids"] == "supplier"
            assert set(json.loads(row["aliases"])) == set(cluster.variants)
            assert row["run_id"] == document_name and row["input_pdf"] == document_name
            assert row["run_status"] == "completed" and row["mapping_status"] == "current_attempt"
            assert row["application_attempt"] == "1"
        assert mapping_path.read_bytes() == original_mapping


def test_pseudonym_csv_retains_repair_attempts_and_safe_spreadsheet_values() -> None:
    import csv
    import json
    from spec_redaction.review.candidates import PseudonymCSVReport

    with TemporaryDirectory() as directory:
        path = Path(directory) / "mappings.csv"
        cluster = EntityCluster(
            cluster_id="supplier", canonical_text='Ren\u00e9e, "Builders"',
            variants=['Ren\u00e9e, "Builders"'], entity_type=EntityType.NAMED_SUPPLIER,
            confidence=0.9, proposed_action=ActionType.PSEUDONYMIZE,
            total_occurrences=1, pages=[1],
        )
        report = PseudonymCSVReport(
            path, input_pdf="source.pdf", output_pdf="output.pdf",
            run_id="repair", mode="autonomous", operation="process_document",
        )
        report.begin_application()
        report.record_mapping(cluster, "ORG_1", 1)
        report.write(status="in_progress")
        report.begin_application()
        report.record_mapping(cluster, "@CUSTOM", 2, original_identity="=private")
        report.write(status="quarantined")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 2
        assert rows[0]["mapping_status"] == "superseded_attempt" and rows[0]["application_attempt"] == "1"
        assert rows[1]["mapping_status"] == "current_attempt" and rows[1]["application_attempt"] == "2"
        assert rows[1]["pseudonym"] == "'@CUSTOM" and rows[1]["original_identity"] == "'=private"
        assert rows[1]["document_text"] == cluster.canonical_text
        assert json.loads(rows[1]["aliases"]) == cluster.variants
        assert all(row["run_status"] == "quarantined" for row in rows)
        assert b"\r\r\n" not in path.read_bytes()


def test_candidate_csv_preserves_detections_and_review_outcomes() -> None:
    import csv
    import json
    from spec_redaction.review.candidates import CandidateCSVReport

    with TemporaryDirectory() as directory:
        path = Path(directory) / "candidates.csv"
        text = 'Acme, "Construction" LLC'
        spans = _document(text).spans
        rule = Finding(
            entity_text=text, entity_type=EntityType.NAMED_SUPPLIER,
            source=DetectionSource.RULE, confidence=0.8, spans=spans,
            occurrences=[spans], evidence={"rule_id": "supplier_1"},
            context_snippet="Supplier:\n" + text,
        )
        reviewed = rule.model_copy(update={
            "source": "llm", "confidence": 0.9, "llm_action": "keep",
            "reason": "Generic technical usage",
        })
        report = CandidateCSVReport(
            path, input_pdf="source.pdf", output_pdf="output.pdf",
            run_id="run-1", mode="autonomous", operation="process_document",
        )
        report.add_findings([rule], stage="rule_candidates")
        report.add_findings([reviewed], stage="llm_review")
        report.add_findings([reviewed], stage="llm_review")
        report.write(status="in_progress")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            initial = list(csv.DictReader(handle))
        assert len(initial) == 2
        assert {row["detection_source"] for row in initial} == {"rule", "llm"}
        assert all(row["entity_text"] == text and row["pages"] == "1" for row in initial)
        assert initial[0]["context"] == "Supplier:\n" + text
        assert initial[0]["occurrence_count"] == "1"
        assert json.loads(initial[0]["evidence"])["rule_id"] == "supplier_1"
        assert initial[0]["decision_status"] == "pending"
        rule.entity_text = "Changed after policy filtering"
        cluster = EntityCluster(
            cluster_id="supplier", canonical_text=text, variants=[text],
            entity_type=EntityType.NAMED_SUPPLIER, confidence=0.9,
            proposed_action=ActionType.KEEP, spans=spans,
            total_occurrences=1, pages=[1],
        )
        report.write(status="quarantined", clusters=[cluster], decisions=[{
            "cluster_id": "supplier", "action": "keep", "decision_maker": "human",
        }])
        with path.open(encoding="utf-8-sig", newline="") as handle:
            final = list(csv.DictReader(handle))
        assert len(final) == 2
        assert all(row["entity_text"] == text for row in final)
        assert all(row["run_id"] == "run-1" and row["run_status"] == "quarantined" for row in final)
        assert all(row["final_action"] == "keep" and row["decision_maker"] == "human" for row in final)
        assert all(row["decision_status"] == "reviewed" for row in final)


def test_candidate_csv_handles_empty_unicode_and_spreadsheet_formulas() -> None:
    import csv
    from spec_redaction.review.candidates import CandidateCSVReport

    with TemporaryDirectory() as directory:
        path = Path(directory) / "candidates.csv"
        report = CandidateCSVReport(
            path, input_pdf="=source.pdf", output_pdf="output.pdf",
            run_id="run-2", mode="autonomous", operation="process_document",
        )
        report.write(status="in_progress")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == list(CandidateCSVReport.fields)
            assert list(reader) == []
        texts = ["=SUM(1,2)", "+123456789", "-1+2", "@SUM(1)", "  =1+1", "\tvalue", "Ren\u00e9e & Associates"]
        for text in texts:
            report.add_findings([Finding(
                entity_text=text, entity_type=EntityType.OWNER_CLIENT_NAME,
                source=DetectionSource.RULE, confidence=0.8,
                spans=_document(text).spans,
            )], stage="rule_candidates")
        report.write(status="completed", clusters=[], decisions=[])
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(texts)
        assert all(row["entity_text"] == "'" + text for row, text in zip(rows[:-1], texts[:-1]))
        assert rows[-1]["entity_text"] == texts[-1]
        assert all(row["input_pdf"] == "'=source.pdf" for row in rows)
        assert all(row["decision_status"] == "not_selected" and not row["final_action"] for row in rows)


def test_candidate_csv_retains_rules_when_llm_detection_is_interrupted() -> None:
    import csv
    from types import SimpleNamespace
    from unittest.mock import Mock

    for rule_first in (False, True):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            document = _document("person@example.org\nAcme LLC")
            findings = [Finding(
                entity_text="person@example.org", entity_type=EntityType.EMAIL_ADDRESS,
                source=DetectionSource.RULE, confidence=1.0, spans=document.spans[:1],
            ), Finding(
                entity_text="Acme LLC", entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.RULE, confidence=0.5, spans=document.spans[1:],
            )]
            previous_callback = object()
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {
                "detection": {"rule_first_enabled": rule_first},
                "paths": {"reports_dir": str(root / "reports")},
            }
            pipeline.rule_detector = Mock()
            pipeline.rule_detector._get_full_text.return_value = "person@example.org\nAcme LLC"
            pipeline.rule_detector.detect.return_value = findings
            pipeline.rule_detector.detect_lexicon_matches.return_value = []
            pipeline.rule_detector.detect_scored_candidates.return_value = []
            pipeline.rule_detector.detect_uncovered_candidates.return_value = []
            pipeline.policy_engine = PolicyEngine()
            pipeline.learned_lexicon = LearnedLexicon(root / "learned.jsonl")
            pipeline.profiler = SimpleNamespace(profile=lambda _document: {}, cached_profile=lambda _document: {})
            pipeline.alias_propagator = SimpleNamespace(propagate=lambda *_args: [])
            pipeline.llm_detector = SimpleNamespace(
                progress_callback=previous_callback,
                entity_detector=SimpleNamespace(selfcheck=lambda: True),
                detect=Mock(side_effect=KeyboardInterrupt()),
                verify_candidates=Mock(side_effect=KeyboardInterrupt()),
                considered_but_kept=[], failures=[],
            )
            result = {"success": False}
            pipeline._start_candidate_report(
                "source.pdf", "output.pdf", "autonomous", "process_document", "interrupted", result,
            )
            try:
                pipeline._run_detection(document)
            except KeyboardInterrupt:
                pipeline._finish_candidate_report(result)
            else:
                raise AssertionError("Expected an interrupted LLM review")
            with Path(result["candidate_csv_path"]).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert {row["entity_text"] for row in rows} == {"person@example.org", "Acme LLC"}
            assert all(row["detection_source"] == "rule" and row["run_status"] == "interrupted" for row in rows)
            assert all(row["decision_status"] == "pending" and not row["final_action"] for row in rows)
            assert pipeline.llm_detector.progress_callback is previous_callback


def _document(text: str) -> Document:
    spans = []
    for line_number, line in enumerate(text.splitlines()):
        line_start = sum(len(part) + 1 for part in text.splitlines()[:line_number])
        for word_number, match in enumerate(re.finditer(r"\S+", line)):
            start = line_start + match.start()
            end = line_start + match.end()
            spans.append(Span(
                text=match.group(),
                start_char=start,
                end_char=end,
                page_number=1,
                bbox=[0, 0, 100, 100],
                block_number=line_number,
                line_number=0,
                word_number=word_number,
            ))
    return Document(
        filename="synthetic.pdf",
        page_count=1,
        spans=spans,
    )


def test_span_range_index_matches_linear_scan_exactly() -> None:
    from spec_redaction.models.document import SpanRangeIndex

    spans = [
        Span(
            text=f"span-{position}", start_char=start, end_char=end,
            page_number=1, bbox=[0, 0, 10, 10],
        )
        for position, (start, end) in enumerate([
            (20, 25), (0, 10), (5, 35), (20, 25), (11, 11),
            (40, 37), (26, 29), (0, 100),
        ])
    ]
    spans.append(spans[0])
    index = SpanRangeIndex(spans)
    for start in range(-2, 103):
        for end in range(-2, 103):
            expected = [
                span for span in spans
                if max(span.start_char, start) < min(span.end_char, end)
            ]
            actual = index.find(start, end)
            assert [id(span) for span in actual] == [id(span) for span in expected]
            assert index.overlaps(start, end) == bool(expected)
    index = SpanRangeIndex(spans, strict_ranges=False)
    for start in range(-2, 103):
        for end in range(-2, 103):
            expected = [span for span in spans if span.start_char < end and span.end_char > start]
            assert [id(span) for span in index.find(start, end)] == [id(span) for span in expected]
            assert index.overlaps(start, end) == bool(expected)
    assert SpanRangeIndex([]).find(0, 10) == []


def test_span_coverage_index_matches_legacy_overlap_and_updates() -> None:
    from spec_redaction.models.document import SpanCoverageIndex

    spans = [
        Span(text="covered", start_char=start, end_char=end,
             page_number=page, bbox=[0, 0, 10, 10])
        for page, start, end in [
            (1, 0, 10), (1, 4, 4), (1, 12, 11),
            (2, 18, 24), (3, 0, 100),
        ]
    ]
    index = SpanCoverageIndex(iter(spans))
    for updated in (False, True):
        if updated:
            added = Span(text="later", start_char=30, end_char=45,
                         page_number=4, bbox=[0, 0, 10, 10])
            spans.append(added)
            index.add([added])
        for page in range(1, 5):
            for start in range(50):
                for end in range(50):
                    candidate = Span(text="query", start_char=start, end_char=end,
                                     page_number=page, bbox=[0, 0, 10, 10])
                    expected = any(
                        span.page_number == candidate.page_number
                        and candidate.start_char < span.end_char
                        and candidate.end_char > span.start_char
                        for span in spans
                    )
                    assert index.overlaps(candidate) == expected


def test_rule_span_index_is_scoped_and_rebuilt_after_span_changes() -> None:
    from unittest.mock import patch

    detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
    document = _document("Alpha Beta Gamma")
    matches = [{
        "entity_type": "materials_products", "action": "keep", "source": "human",
        "start": 0, "end": 10, "matched_text": "Alpha Beta",
    }]

    def check(current):
        expected = [
            span for span in current.spans
            if max(span.start_char, 0) < min(span.end_char, 10)
        ]
        findings = detector.detect_lexicon_matches(current, matches)
        assert [id(span) for span in findings[0].spans] == [id(span) for span in expected]
        assert detector._span_range_index is None

    check(document)
    document.spans.reverse()
    check(document)
    document.spans[0].start_char = 0
    document.spans[0].end_char = 2
    check(document)
    document.spans.append(document.spans[-1])
    check(document)
    check(document.model_copy(update={"spans": document.spans[-1:]}))
    with patch(
        "spec_redaction.detection.rule_detector.SpanRangeIndex.find",
        side_effect=RuntimeError("range failure"),
    ):
        try:
            detector.detect_lexicon_matches(document, matches)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected the range lookup failure")
    assert detector._span_range_index is None
    check(document)


def test_indexed_alias_propagation_matches_linear_occurrences() -> None:
    from unittest.mock import patch
    from spec_redaction.detection.propagator import AliasPropagator

    document = _document(
        "Acme Construction LLC supplies products.\n"
        "ACME Construction LLC and ACME are named suppliers.\n"
        "Acme-Construction LLC provides materials.\n"
        "ACMExtra is unrelated."
    )
    document.spans.append(Span(
        text="", start_char=2, end_char=2, page_number=1, bbox=[0, 0, 10, 10],
    ))
    document.spans.reverse()
    profile = {"entities": [{
        "canonical": "Acme Construction LLC", "aliases": ["ACME"],
        "entity_type": "named_supplier", "id": "acme-identity",
    }]}

    class LinearIndex:
        def __init__(self, spans, **kwargs):
            self.spans = spans

        def find(self, start, end):
            return [span for span in self.spans
                    if span.start_char < end and span.end_char > start]

    propagator = AliasPropagator()
    with patch("spec_redaction.detection.propagator.SpanRangeIndex", LinearIndex):
        expected = propagator.propagate(document, profile)
    actual = propagator.propagate(document, profile)

    def signature(findings):
        return [
            (finding.entity_text, finding.entity_type, finding.entity_id,
             [id(span) for span in finding.spans],
             [[id(span) for span in occurrence] for occurrence in finding.occurrences])
            for finding in findings
        ]

    assert signature(actual) == signature(expected)
    assert not any(span.text == "ACMExtra" for finding in actual for span in finding.spans)


def test_profile_propagation_rejects_conflicting_and_generic_aliases() -> None:
    from spec_redaction.detection.propagator import AliasPropagator

    document = _document(
        "Acme Construction LLC (ACME)\nAcme Controls Inc. (ACME)\n"
        "Product: Panel System\nManufacturer\nACME supplies products."
    )
    profile = {"entities": [{
        "canonical": "Acme Construction LLC", "entity_type": "named_supplier",
        "aliases": ["ACME", "Panel System", "Manufacturer"], "id": "org_acme_construction",
    }, {
        "canonical": "Acme Controls Inc.", "entity_type": "named_supplier",
        "aliases": ["ACME"], "id": "org_acme_controls",
    }, {
        "canonical": "Panel System", "entity_type": "basis_of_design",
        "aliases": [], "id": "org_stale_product",
    }]}
    findings = AliasPropagator().propagate(document, profile)
    assert not any(finding.entity_text in {"ACME", "Manufacturer"} for finding in findings)
    product = [finding for finding in findings if finding.entity_text == "Panel System"]
    assert len(product) == 1 and product[0].entity_type == EntityType.BASIS_OF_DESIGN
    assert product[0].entity_id is None


def test_profile_propagation_audits_alias_and_requires_word_separators() -> None:
    from spec_redaction.detection.propagator import AliasPropagator

    document = _document(
        "Acme Construction LLC (ACL)\nACME-Construction LLC\n"
        "AcmeConstruction LLC\nACLExtra is unrelated.\nACL supplies products."
    )
    profile = {"entities": [{
        "canonical": "Acme Construction LLC", "entity_type": "named_supplier",
        "aliases": ["ACL"], "id": "org_acme_construction",
    }]}
    findings = AliasPropagator().propagate(document, profile)
    assert len(findings) == 4
    assert all(finding.evidence["profile_canonical"] == "Acme Construction LLC" for finding in findings)
    assert all(finding.evidence["matched_alias"] == finding.entity_text for finding in findings)
    assert all(finding.evidence["matched_text"] for finding in findings)
    assert not any(span.block_number in {2, 3} for finding in findings for span in finding.spans)
    assert {finding.entity_id for finding in findings} == {"org_acme_construction"}


def test_date_and_percentage_line_text_is_reused_only_within_detection() -> None:
    from unittest.mock import patch
    import spec_redaction.detection.rule_detector as rules
    from spec_redaction.detection.rule_detector import _indexed_spans

    text = (
        "Issued: June 12, 2026\nASTM: June 12, 2026\n"
        "Contractor Fee: 5%\nMinimum slope: 5%"
    )
    document = _document(text)
    detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
    dates = [match.span() for match in re.finditer("June 12, 2026", text)]
    percentages = [match.span() for match in re.finditer("5%", text)]

    @_indexed_spans
    def check(current_detector, current_document):
        return [(
            [current_detector._date_is_identifying(current_document, *bounds) for bounds in dates],
            [current_detector._percentage_is_sensitive(current_document, *bounds) for bounds in percentages],
        ) for _ in range(20)]

    for expected in (([True, False], [True, False]), ([True, True], [True, True])):
        with patch.object(rules, "preserve_line_boundaries", wraps=rules.preserve_line_boundaries) as normalized:
            assert all(result == expected for result in check(detector, document))
        assert normalized.call_count == 1
        assert detector._span_range_index is None and detector._line_text_snapshot is None
        for span in document.spans:
            span.block_number = 0

    with patch.object(rules, "preserve_line_boundaries", side_effect=RuntimeError("line failure")):
        try:
            check(detector, document)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected line normalization failure")
    assert detector._span_range_index is None and detector._line_text_snapshot is None


def test_explicit_alias_search_reuses_matches_without_merging_identities() -> None:
    from unittest.mock import patch
    from spec_redaction.detection.identity import organization_id

    document = _document(
        "Alpha Building Systems LLC (ABS)\n" * 12
        + "ABS provides products.\nAlpha Building Services LLC (ABS)\n"
        + "ABSExtra and abs are unrelated."
    )
    detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
    text = detector._get_full_text(document)
    original_compile = re.compile
    with patch("spec_redaction.detection.rule_detector.re.compile", wraps=original_compile) as compiled:
        with patch.object(detector, "_find_spans_for_text_range", wraps=detector._find_spans_for_text_range) as lookups:
            findings = detector._detect_explicit_aliases(document)

    expected_spans = [
        [id(span) for span in document.spans
         if max(span.start_char, match.start()) < min(span.end_char, match.end())]
        for match in re.finditer(r"(?<![A-Za-z0-9])ABS(?![A-Za-z0-9])", text)
    ]
    identities = [organization_id(value) for value in (
        "Alpha Building Systems LLC", "Alpha Building Services LLC",
    )]
    ordered_spans = [expected_spans, expected_spans[-1:] + expected_spans[:-1]]
    assert [
        (finding.entity_id, [id(span) for span in finding.spans])
        for finding in findings
    ] == [(identity, spans) for identity, occurrences in zip(identities, ordered_spans)
          for spans in occurrences]
    assert len(findings) == 28 and lookups.call_count == 28
    assert sum(
        call.args[0] == r"(?<![A-Za-z0-9])abs(?![A-Za-z0-9])"
        for call in compiled.call_args_list
    ) == 1
    assert all(
        finding.entity_text == "ABS"
        and finding.entity_type == EntityType.NAMED_SUPPLIER
        and finding.evidence == {"explicit_alias": True}
        and len(finding.occurrences) == 1
        for finding in findings
    )


def test_learned_lexicon_probation_and_scopes() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "learned.jsonl")
        lexicon.record_decision(
            "Acme Construction LLC",
            "named_supplier",
            "pseudonymize",
            source="llm",
            document_text="Acme Construction LLC (ACME)",
            document_id="spec-a.pdf",
            aliases=["ACME"],
        )
        lexicon.record_decision(
            "Acme Construction LLC",
            "named_supplier",
            "pseudonymize",
            source="llm",
            document_text="Acme Construction LLC (ACME)",
            document_id="spec-a.pdf",
            aliases=["ACME"],
        )
        assert not lexicon.active_entries()
        lexicon.record_decision(
            "Acme Construction LLC",
            "named_supplier",
            "pseudonymize",
            source="llm",
            document_text="Acme Construction LLC (ACME)",
            document_id="spec-b.pdf",
            aliases=["ACME"],
        )
        matches = lexicon.find_matches("ACME used on this project")
        assert len(matches) == 1
        assert matches[0]["matched_text"] == "ACME"

        lexicon.record_decision(
            "Safe Standard",
            "materials_products",
            "keep",
            source="human",
            document_text="same specification",
            document_id="spec-a.pdf",
        )
        assert len(lexicon.active_entries(
            document_hash=lexicon.document_hash("same specification"),
            action="keep",
        )) == 1
        lexicon.record_decision(
            "Safe Standard",
            "materials_products",
            "remove",
            source="human",
            document_text="another specification",
            document_id="spec-c.pdf",
        )
        assert len(lexicon.active_entries(
            document_hash=lexicon.document_hash("another specification"),
            action="remove",
        )) == 1
        lexicon.record_decision(
            "Acme LLC",
            "named_supplier",
            "pseudonymize",
            source="human",
            document_text="same specification",
            scope="project",
            project_id="project-a",
        )
        assert lexicon.active_entries(project_id="project-a")
        assert not any(
            entry["text"] == "Acme LLC"
            for entry in lexicon.active_entries(project_id="project-b")
        )


def test_lexicon_machine_learning_requires_observed_identity_and_aliases() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        assert not lexicon.record_decision(
            "Invented Supplier LLC", "named_supplier", "pseudonymize",
            source="llm", document_text="Ordinary technical text", scope="global",
        )
        source = "Acme Construction LLC (ACL)\nProduct: Panel System\nUnrelated abbreviation: ACME"
        assert lexicon.record_decision(
            "Acme Construction LLC", "named_supplier", "pseudonymize",
            source="llm", document_text=source, aliases=["ACL", "Panel System", "ACME", "Absent"],
        )
        assert lexicon.entries[0]["aliases"] == ["ACL"]
        assert not lexicon.active_entries()


def test_lexicon_preserves_formatting_aliases_and_human_decisions() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        assert lexicon.record_decision(
            "Acme Construction Inc.", "named_supplier", "pseudonymize", source="human",
            document_text="Acme Construction Inc.", scope="global",
            aliases=["Acme Construction, Inc."],
        )
        assert lexicon.entries[0]["aliases"] == ["Acme Construction, Inc."]
        matches = lexicon.find_matches("Acme Construction,\nInc. supplies products.")
        assert len(matches) == 1 and matches[0]["matched_text"] == "Acme Construction,\nInc."
        aliases = list(lexicon.entries[0]["aliases"])
        lexicon.record_decision(
            "Acme Construction Inc.", "named_supplier", "pseudonymize", source="llm",
            document_text="Acme Construction Inc. (ACI)", scope="global", aliases=["ACI"],
        )
        assert lexicon.entries[0]["source"] == "human"
        assert lexicon.entries[0]["aliases"] == aliases


def test_lexicon_conflicting_machine_aliases_are_flagged_without_rewriting_rows() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        lexicon.entries = [{
            "text": company, "norm": company.lower(), "entity_type": "named_supplier",
            "action": "pseudonymize", "source": "llm", "scope": "global",
            "support": 2, "aliases": ["ACL"],
        } for company in ("Acme Construction LLC", "Acme Controls LLC")]
        matches = lexicon.find_matches("ACL provides products.")
        assert len(matches) == 2
        assert all(match["action"] == "flag" and match["alias_conflict"] for match in matches)
        assert all(entry["action"] == "pseudonymize" for entry in lexicon.entries)


def test_lexicon_refuses_cross_identity_alias_learning_and_uncertainty() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        lexicon.record_decision("Panel System", "basis_of_design", "pseudonymize",
                                source="human", document_text="Panel System", scope="global")
        lexicon.record_decision("Acme Construction LLC", "named_supplier", "pseudonymize",
                                source="llm", document_text="Acme Construction LLC (Panel System)",
                                aliases=["Panel System"], scope="global")
        assert lexicon.entries[1]["aliases"] == []
        assert not lexicon.record_decision("Unresolved Name", "named_supplier", "flag",
                                           source="llm", document_text="Unresolved Name", scope="global")
        lexicon.entries.append({
            "text": "Unresolved Name", "norm": "unresolved name", "entity_type": "named_supplier",
            "action": "pseudonymize", "source": "llm", "scope": "global", "support": 5,
            "classification_rejected": True,
        })
        assert not any(entry["text"] == "Unresolved Name" for entry in lexicon.active_entries())


def test_uncertain_autonomous_fallback_is_not_learned_as_global_identity() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    document = _document("Unresolved Name\nConfirmed Supplier LLC")
    clusters = [SimpleNamespace(
        cluster_id="uncertain", canonical_text="Unresolved Name", entity_type="named_supplier",
        variants=["Unresolved Name"], spans=document.spans[:2], llm_action=ActionType.FLAG,
    ), SimpleNamespace(
        cluster_id="confirmed", canonical_text="Confirmed Supplier LLC", entity_type="named_supplier",
        variants=["Confirmed Supplier LLC"], spans=document.spans[2:], llm_action=ActionType.PSEUDONYMIZE,
    )]
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
    pipeline.settings_config = {"detection": {"learned_lexicon_scope": "global"}}
    pipeline.learned_lexicon = SimpleNamespace(record_decisions=Mock())
    pipeline._learn_confirmed_decisions(document, clusters, [{
        "cluster_id": cluster.cluster_id, "decision_maker": "llm_autonomous", "action": "pseudonymize",
    } for cluster in clusters])
    records = pipeline.learned_lexicon.record_decisions.call_args.args[0]
    assert [record["text"] for record in records] == ["Confirmed Supplier LLC"]
    pipeline.learned_lexicon.record_decisions.reset_mock()
    pipeline._learn_confirmed_decisions(document, clusters, [{
        "cluster_id": "uncertain", "decision_maker": "human", "action": "pseudonymize",
    }])
    assert pipeline.learned_lexicon.record_decisions.call_args.args[0][0]["source"] == "human"


def test_generic_supplier_candidates_do_not_spend_llm_calls_or_hide_companies() -> None:
    from spec_redaction.detection.supplier_candidates import (
        candidate_evidence, looks_like_proper_name, score_evidence, unexplained_candidates,
    )

    for text in (
        "Installer Qualifications", "Manufacturer's Warranty", "Project Manual",
        "FORMED METAL FABRICATIONS", "Lead-in Cable", "E-mail",
    ):
        evidence = candidate_evidence(text, 0, len(text))
        assert evidence["allowlist"] and score_evidence(evidence) == 0.0, text
        assert not unexplained_candidates(text), text
        assert not looks_like_proper_name(text), text
    for text in ("Thermal Insulation Inc.", "Acme Insulation LLC", "PanelBrandX", "Lead-in Cable LLC"):
        evidence = candidate_evidence(text, 0, len(text))
        assert not evidence["allowlist"], text
        assert looks_like_proper_name(text), text


def test_candidate_scoring_and_technical_exclusions() -> None:
    candidates = unexplained_candidates(
        "PART 1 - GENERAL\nDensShield Tile Backer\nASTM C 840"
    )
    assert any(item["text"] == "DensShield Tile Backer" for item in candidates)
    assert not any("ASTM" in item["text"] for item in candidates)
    assert candidate_route(0.9) == "auto"
    assert candidate_route(0.4) == "verify"
    assert candidate_route(0.1) == "drop"
    assert not unexplained_candidates(
        "Low-emitting Materials\nPS-Type III EPD"
    )


def test_location_candidates_require_context_and_state_zip() -> None:
    import spec_redaction.detection.supplier_candidates as candidates_module

    original = candidates_module.us_city_names
    candidates_module.us_city_names = lambda: {"seattle", "reading"}
    try:
        found = site_location_candidates(
            "Project Address: 123 Main Street, Seattle, WA 98101\n"
            "Reading is a good test"
        )
    finally:
        candidates_module.us_city_names = original
    assert any(
        item["entity_type"] == "site_address" and "98101" in item["text"]
        for item in found
    )
    assert not any(item["text"] == "Reading" for item in found)


def test_rule_first_uses_lexicon_and_verifies_only_midband_candidates() -> None:
    class VerifierStub:
        failures = []
        considered_but_kept = []

        def __init__(self) -> None:
            self.candidates = []

        def verify_candidates(self, candidates):
            self.candidates = list(candidates)
            return []

        def selfcheck(self):
            raise AssertionError("Rule-first mode should not call the full LLM canary")

        def detect(self, _document):
            raise AssertionError("Rule-first mode should not scan the document with the LLM")

    text = "Acme Construction LLC is named.\nDensShield Tile Backer is specified."
    document = _document(text)
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "learned.jsonl")
        lexicon.record_decision(
            "Acme Construction LLC",
            "named_supplier",
            "pseudonymize",
            source="human",
            document_text=text,
            document_id="synthetic.pdf",
        )
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {
            "detection": {
                "rule_first_enabled": True,
                "candidate_auto_threshold": 0.85,
                "candidate_drop_threshold": 0.2,
                "candidate_min_support": 2,
                "confidence_threshold_auto_apply": 0.9,
            }
        }
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.learned_lexicon = lexicon
        pipeline.llm_detector = VerifierStub()
        pipeline.policy_engine = PolicyEngine(
            str(ROOT / "configs" / "policy.yaml"),
            str(ROOT / "configs" / "rules.yaml"),
            str(ROOT / "configs" / "settings.yaml"),
        )

        result = pipeline._run_detection(document)

    assert result["success"]
    assert len(pipeline.llm_detector.candidates) == 1
    assert pipeline.llm_detector.candidates[0].entity_text == "DensShield Tile Backer"
    learned = [
        finding for finding in result["rule_findings"]
        if finding.evidence.get("lexicon")
    ]
    assert learned and learned[0].learned_action == ActionType.PSEUDONYMIZE
    assert result["profile"] == {}
    assert result["candidate_verification_count"] == 1


def test_human_lexicon_keep_preserves_label_but_not_license_or_seal() -> None:
    from spec_redaction.clustering.clusterer import EntityClusterer
    from spec_redaction.review.queue import ReviewQueue

    document = _document("License Number: 54857\nLicense Number: 63713")
    rules = RuleDetector(str(ROOT / "configs/rules.yaml"))
    text = rules._get_full_text(document)
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "learned.jsonl")
        lexicon.record_decision(
            "License Number", "professional_seal", "keep", source="human",
            document_text=text,
        )
        learned = rules.detect_lexicon_matches(
            document, lexicon.find_matches(text, document_hash=lexicon.document_hash(text)),
        )
    assert len(learned) == 2
    rule_findings = rules.detect(document) + learned
    numeric_spans = [span for span in document.spans if span.text.isdigit()]
    rule_findings.extend(Finding(
        entity_text=span.text, entity_type=EntityType.PE_RA_STAMP,
        source=DetectionSource.RULE, confidence=0.99, spans=[span],
    ) for span in numeric_spans)
    seal_span = document.spans[0].model_copy(update={
        "text": "[PROFESSIONAL_SEAL]", "image_kind": "professional_seal",
        "image_bbox": [200, 200, 300, 300], "bbox": [200, 200, 300, 300],
    })
    seal = Finding(
        entity_text=seal_span.text, entity_type=EntityType.PROFESSIONAL_SEAL,
        source=DetectionSource.RULE, confidence=1.0, spans=[seal_span],
        learned_action=ActionType.REMOVE,
    )
    rule_findings.append(seal)
    llm = Finding(
        entity_text="License Number: 54857", entity_type=EntityType.PE_RA_STAMP,
        source=DetectionSource.LLM, confidence=0.99, llm_action=ActionType.REMOVE,
        spans=document.spans[:3], occurrences=[document.spans[:3]],
    )
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.policy_engine = PolicyEngine()
    result = pipeline._run_policy_application(rule_findings + [llm])
    assert result["success"], result
    combined = result["combined_findings"]
    assert seal in combined and seal.spans == [seal_span]
    protected = {
        (span.page_number, span.start_char, span.end_char)
        for finding in learned for span in finding.spans
    }
    native = [finding for finding in combined if not any(span.image_kind for span in finding.spans)]
    for finding in native:
        if finding.recommended_action != ActionType.KEEP:
            assert not any(
                (span.page_number, span.start_char, span.end_char) in protected
                for span in finding.spans
            ), finding
    clusters = EntityClusterer().cluster_findings(native)
    label_clusters = [cluster for cluster in clusters if cluster.canonical_text == "License Number"]
    assert label_clusters and all(cluster.proposed_action == ActionType.KEEP for cluster in label_clusters)
    decisions = [ReviewQueue(pipeline.policy_engine)._make_auto_decision(cluster) for cluster in clusters]
    by_id = {decision["cluster_id"]: decision["action"] for decision in decisions}
    assert all(by_id[cluster.cluster_id] == "keep" for cluster in label_clusters)
    assert all(any(
        span in cluster.spans and by_id[cluster.cluster_id] == "remove"
        for cluster in clusters
    ) for span in numeric_spans)


def test_machine_or_graphic_lexicon_keep_cannot_override_text_rule() -> None:
    label = _document("License Number: 54857").spans[:2]
    rule = Finding(
        entity_text="License Number", entity_type=EntityType.PE_RA_STAMP,
        source=DetectionSource.RULE, confidence=0.95, spans=label,
    )
    for source in ("llm", "human"):
        keep_spans = label if source == "llm" else [span.model_copy(update={
            "image_kind": "professional_seal", "image_bbox": span.bbox,
        }) for span in label]
        keep = Finding(
            entity_text="License Number", entity_type=EntityType.PROFESSIONAL_SEAL,
            source=DetectionSource.RULE, confidence=0.99, spans=keep_spans,
            learned_action=ActionType.KEEP,
            evidence={"lexicon": True, "lexicon_source": source},
        )
        combined = PolicyEngine().combine_detections([rule, keep], [])
        assert rule in combined and rule.spans == label


def test_rule_first_reuses_only_document_matched_cached_profiles() -> None:
    import hashlib

    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.detection.propagator import AliasPropagator

    class ClientStub:
        deployment_name = "test"
        failures = []
        considered_but_kept = []

        def call_with_retries(self, *_args):
            raise AssertionError("Cached profile lookup must not call the LLM")

        def verify_candidates(self, candidates, document_context=None):
            return []

    document = _document("Alexandria Real Estate Equities requires submittals.")
    with TemporaryDirectory() as directory:
        client = ClientStub()
        profiler = DocumentProfiler(client, {}, str(Path(directory) / "cache"))
        assert profiler.cached_profile(document) == {}
        text = profiler._full_text(document)
        namespace = hashlib.sha256(profiler._prompt(text).encode("utf-8")).hexdigest()
        profiler.cache.put(profiler.cache.key(client.deployment_name, text, namespace), {
            "entities": [{
                "canonical": "Alexandria Real Estate Equities",
                "entity_type": "owner_client_name",
                "aliases": [],
            }],
        })
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.learned_lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        pipeline.profiler = profiler
        pipeline.alias_propagator = AliasPropagator()
        pipeline.llm_detector = client
        pipeline.policy_engine = PolicyEngine(
            str(ROOT / "configs" / "policy.yaml"),
            str(ROOT / "configs" / "rules.yaml"),
            str(ROOT / "configs" / "settings.yaml"),
        )
        result = pipeline._run_detection(document)
        assert result["success"], result
        assert any(
            finding.entity_text == "Alexandria Real Estate Equities"
            for finding in result["profile_findings"]
        )
        assert profiler.cached_profile(_document("An unrelated project.")) == {}


def test_rule_first_semantically_reviews_cached_generic_supplier_findings() -> None:
    from spec_redaction.detection.propagator import AliasPropagator

    generic_terms = {
        "FORMED METAL FABRICATIONS",
        "Installer Qualifications",
        "Manufacturer's Warranty",
        "Lead-in Cable",
    }
    company = "Acme Construction LLC"
    document = _document(
        "\n".join(sorted(generic_terms)) + "\n" + company
        + "\nInstaller Qualifications"
    )

    class ProfilerStub:
        def cached_profile(self, _document):
            return {"entities": [
                {"canonical": term, "entity_type": "named_supplier", "aliases": []}
                for term in sorted((generic_terms - {"Lead-in Cable"}) | {company})
            ], "product_to_company": [{"company": company, "product": "Lead-in Cable"}]}

    class VerifierStub:
        failures = []
        considered_but_kept = []

        def __init__(self):
            self.reviewed = []

        def verify_candidates(self, candidates, document_context=None):
            self.reviewed.extend(finding.entity_text for finding in candidates)
            self.considered_but_kept = [
                {"entity_text": finding.entity_text, "entity_type": "materials_products",
                 "confidence": "high", "reason": "Generic specification wording",
                 "candidate_id": candidate_id, "original_entity_type": "named_supplier"}
                for candidate_id, finding in enumerate(candidates)
                if finding.entity_text in generic_terms
            ]
            return [finding.model_copy(update={
                "source": DetectionSource.LLM,
                "confidence": 0.9,
                "llm_action": ActionType.PSEUDONYMIZE,
            }) for finding in candidates if finding.entity_text == company]

    with TemporaryDirectory() as directory:
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.learned_lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        pipeline.profiler = ProfilerStub()
        pipeline.alias_propagator = AliasPropagator()
        pipeline.llm_detector = VerifierStub()
        pipeline.policy_engine = PolicyEngine(
            str(ROOT / "configs" / "policy.yaml"),
            str(ROOT / "configs" / "rules.yaml"),
            str(ROOT / "configs" / "settings.yaml"),
        )
        result = pipeline._run_detection(document)

    assert result["success"], result
    for term in generic_terms:
        assert pipeline.llm_detector.reviewed.count(term) == (1 if term == "Lead-in Cable" else 0), term
    targets = [finding.entity_text for finding in result["findings"]
               if pipeline.policy_engine.get_action_for_finding(finding) != ActionType.KEEP]
    assert not generic_terms.intersection(targets), targets
    assert company in targets


def test_candidate_keep_requires_confidence_and_safe_policy_classification() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    candidate = Finding(
        entity_text="Installer Qualifications", entity_type="named_supplier",
        source="rule", confidence=0.99,
    )
    decisions = [
        ("high", "materials_products", "keep", True),
        ("medium", "materials_products", "keep", False),
        ("low", "materials_products", "keep", False),
        ("high", "named_supplier", "keep", False),
        ("high", "not_a_policy_type", "keep", False),
        ("high", "materials_products", "remove", False),
    ]
    for confidence, entity_type, action, safe in decisions:
        client = SimpleNamespace(deployment_name="semantic-test", call_with_retries=Mock(
            return_value={"decisions": [{
                "candidate_id": 0, "decision": "keep", "entity_type": entity_type,
                "action": action, "confidence": confidence, "reason": "Classification",
            }]}
        ))
        with TemporaryDirectory() as directory:
            detector = LLMDetector(client, {"entity_types": {
                "named_supplier": {"action": "pseudonymize"},
                "materials_products": {"action": "keep"},
            }}, cache_dir=directory)
            findings = detector.verify_candidates([candidate], document_context={
                "review_purpose": "semantic_identity_gate",
            })
        if safe:
            assert not findings
            assert detector.considered_but_kept[0]["confidence"] == "high"
        else:
            assert len(findings) == 1 and findings[0].llm_action == ActionType.FLAG
            assert not detector.considered_but_kept
        prompt = client.call_with_retries.call_args.args[0]
        assert "pre-redaction semantic identity review" in prompt
        assert "actual identity evidence" in prompt


def test_llm_classification_uses_complete_policy_and_shared_taxonomy() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    import yaml
    from spec_redaction.detection.llm_detector import LLMDetector
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.llm.hardening import PROFILE_SCHEMA, askable_types, build_prompt

    policy = yaml.safe_load((ROOT / "configs/policy.yaml").read_text(encoding="utf-8"))
    cases = (
        ("Northfield Design LLC", "architect_firm_name", "pseudonymize"),
        ("Northfield Supply LLC", "named_supplier", "pseudonymize"),
        ("Northfield Installation Inc.", "named_subcontractor", "pseudonymize"),
        ("Avery Quinn", "project_manager_name", "remove"),
        ("Northfield Research Building", "project_name", "pseudonymize"),
        ("P-2047", "project_number", "pseudonymize"),
        ("C-2047", "contract_number", "pseudonymize"),
        ("Northfield Panel ZX3", "basis_of_design", "pseudonymize"),
    )
    decisions = [{
        "candidate_id": index, "decision": "sensitive", "entity_type": entity_type,
        "action": action, "confidence": "high", "reason": "Source role and labeled value",
        "evidence_text": f"Source field identifying {entity_type}: {text}",
    } for index, (text, entity_type, action) in enumerate(cases)]
    client = SimpleNamespace(deployment_name="taxonomy-test", call_with_retries=Mock(
        return_value={"decisions": decisions},
    ))
    candidates = [Finding(
        entity_text=text, entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.RULE, confidence=0.8,
        entity_id=f"org_previous_{index}",
        context_snippet=f"Source field identifying {entity_type}: {text}",
    ) for index, (text, entity_type, _action) in enumerate(cases)]
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, policy, cache_dir=directory, cache_enabled=False)
        findings = detector.verify_candidates(candidates)
    assert [finding.entity_type for finding in findings] == [item[1] for item in cases]
    assert [finding.entity_id for finding in findings] == [
        f"org_previous_{index}" if index < 3 else None for index in range(len(cases))
    ]
    assert set(PROFILE_SCHEMA["properties"]["entities"]["items"]["properties"]["entity_type"]["enum"]) == {
        entity_type.value for entity_type in EntityType
    }
    prompt = client.call_with_retries.call_args.args[0]
    catalog, _end = json.JSONDecoder().raw_decode(prompt.split("Policy:\n", 1)[1])
    assert set(catalog) == set(policy["entity_types"]), set(policy["entity_types"]) - set(catalog)
    from spec_redaction.llm.hardening import ENTITY_CLASSIFICATION_RULES

    profiler = DocumentProfiler.__new__(DocumentProfiler)
    profiler.policy_config = policy
    identity_prompt = profiler._identity_prompt("source text")
    identity_catalog, _end = json.JSONDecoder().raw_decode(
        identity_prompt.split("Allowed identity types and policy:\n", 1)[1]
    )
    assert {entity_type for _text, entity_type, _action in cases} <= set(identity_catalog)
    prompts = (
        prompt, identity_prompt, profiler._prompt("source text"),
        build_prompt(askable_types(policy), "front matter", "source text", policy=policy),
    )
    assert all(ENTITY_CLASSIFICATION_RULES in text for text in prompts)


def test_candidate_review_rejects_unknown_sensitive_entity_type() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    client = SimpleNamespace(deployment_name="taxonomy-test", call_with_retries=Mock(
        return_value={"decisions": [{
            "candidate_id": 0, "decision": "sensitive", "entity_type": "entity",
            "action": "pseudonymize", "confidence": "high", "reason": "Unspecified identity class",
        }]},
    ))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {"named_supplier": {"action": "pseudonymize"}}},
                               cache_dir=directory, cache_enabled=False)
        findings = detector.verify_candidates([Finding(
            entity_text="Northfield Supply LLC", entity_type=EntityType.NAMED_SUPPLIER,
            source=DetectionSource.RULE, confidence=0.8,
        )])
    assert len(findings) == 1 and findings[0].llm_action == ActionType.FLAG, findings


def test_candidate_classification_changes_require_source_evidence() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    text = "Northfield Design LLC"
    context = f"Architect: {text}"
    for evidence_text, supported in (
        ("", False),
        (text, False),
        ("Architect: Elsewhere LLC", False),
        (context, True),
    ):
        client = SimpleNamespace(deployment_name="evidence-test", call_with_retries=Mock(
            return_value={"decisions": [{
                "candidate_id": 0, "decision": "sensitive",
                "entity_type": "architect_firm_name", "action": "pseudonymize",
                "confidence": "high", "reason": "Named architect in the source field",
                "evidence_text": evidence_text,
            }]},
        ))
        with TemporaryDirectory() as directory:
            detector = LLMDetector(client, {"entity_types": {
                "named_supplier": {"action": "pseudonymize"},
                "architect_firm_name": {"action": "pseudonymize"},
            }}, cache_dir=directory, cache_enabled=False)
            findings = detector.verify_candidates([Finding(
                entity_text=text, entity_type="named_supplier", source="rule",
                confidence=0.7, context_snippet=context, entity_id="org_northfield_design",
            )])
        assert len(findings) == 1
        assert findings[0].llm_action == (ActionType.PSEUDONYMIZE if supported else ActionType.FLAG)
        assert findings[0].entity_type == ("architect_firm_name" if supported else "named_supplier")
        assert findings[0].evidence["classification_evidence_valid"] is supported


def test_uncertain_candidate_does_not_invent_new_type_or_identity() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    client = SimpleNamespace(deployment_name="uncertain-test", call_with_retries=Mock(
        return_value={"decisions": [{
            "candidate_id": 0, "decision": "uncertain", "entity_type": "building_name",
            "action": "generalize", "confidence": "low", "reason": "No site identity evidence",
        }]},
    ))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"},
            "building_name": {"action": "generalize"},
        }}, cache_dir=directory, cache_enabled=False)
        findings = detector.verify_candidates([Finding(
            entity_text="Northfield", entity_type="named_supplier", source="rule",
            confidence=0.7, entity_id="org_previous",
        )])
    assert findings[0].llm_action == ActionType.FLAG
    assert findings[0].entity_type == "named_supplier"
    assert findings[0].entity_id is None


def test_candidate_review_rejects_generic_company_classification() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    for text in ("Installer Qualifications", "Manufacturer's Warranty", "Project Manual"):
        client = SimpleNamespace(deployment_name="generic-class-test", call_with_retries=Mock(
            return_value={"decisions": [{
                "candidate_id": 0, "decision": "sensitive", "entity_type": "named_supplier",
                "action": "pseudonymize", "confidence": "high", "reason": "Capitalized heading",
            }]},
        ))
        with TemporaryDirectory() as directory:
            detector = LLMDetector(client, {"entity_types": {
                "named_supplier": {"action": "pseudonymize"},
            }}, cache_dir=directory, cache_enabled=False)
            findings = detector.verify_candidates([Finding(
                entity_text=text, entity_type="named_supplier", source="rule", confidence=0.7,
            )])
        assert findings[0].llm_action == ActionType.FLAG, text


def test_candidate_keep_cannot_hide_named_identity_or_unproved_type_change() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector
    from spec_redaction.detection.supplier_candidates import candidate_matches

    assert not candidate_matches("Installing Company")
    assert candidate_matches("Acme Installing Company")

    for text, context, quote, safe in (
        ("Acme Construction LLC", "Manufacturer: Acme Construction LLC", "Manufacturer: Acme Construction LLC", False),
        ("PanelBrandX", "Product: PanelBrandX", "", False),
        ("PanelBrandX\u2122", "Product: PanelBrandX\u2122", "Product: PanelBrandX\u2122", False),
        ("Acme Installing Company", "Manufacturer: Acme Installing Company", "Manufacturer: Acme Installing Company", False),
        ("Installing Company", "Role: Installing Company", "", True),
        ("Tubular steel", "Material: Tubular steel", "", False),
        ("Tubular steel", "Material: Tubular steel", "Material: Tubular steel", True),
    ):
        client = SimpleNamespace(deployment_name="keep-evidence-test", call_with_retries=Mock(
            return_value={"decisions": [{
                "candidate_id": 0, "decision": "keep", "entity_type": "materials_products",
                "action": "keep", "confidence": "high", "reason": "Technical classification",
                "evidence_text": quote,
            }]},
        ))
        with TemporaryDirectory() as directory:
            detector = LLMDetector(client, {"entity_types": {
                "named_supplier": {"action": "pseudonymize"}, "materials_products": {"action": "keep"},
            }}, cache_dir=directory, cache_enabled=False)
            findings = detector.verify_candidates([Finding(
                entity_text=text, entity_type="named_supplier", source="rule", confidence=0.7,
                context_snippet=context,
            )])
        assert bool(detector.considered_but_kept) is safe, text
        assert not findings if safe else findings[0].llm_action == ActionType.FLAG
        if not safe:
            assert findings[0].evidence["llm_verdict"] == "keep"


def test_rule_first_bypasses_only_fully_protected_native_technical_candidates() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch
    from spec_redaction.detection.propagator import AliasPropagator

    for mixed, flagged in ((False, False), (True, False), (False, True)):
        text = "Trenching shall extend to the required depth.\nEmail: contact@example.com"
        if mixed:
            text += "\nManufacturer: Trenching Inc."
        document = _document(text)
        captured = []

        def review(candidates, document_context=None):
            captured.extend(candidates)
            return []

        with TemporaryDirectory() as directory:
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
            pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
            pipeline.policy_engine = PolicyEngine()
            pipeline.learned_lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
            pipeline.profiler = SimpleNamespace(cached_profile=lambda document: {"entities": [{
                "canonical": "Trenching", "entity_type": "named_supplier", "aliases": [],
            }]})
            pipeline.alias_propagator = AliasPropagator()
            pipeline.llm_detector = SimpleNamespace(
                verify_candidates=review, failures=[], considered_but_kept=[],
            )
            original_action = pipeline.policy_engine.get_action_for_finding

            def action(finding):
                if flagged and finding.entity_text == "Trenching":
                    return ActionType.FLAG
                return original_action(finding)

            with patch.object(pipeline.policy_engine, "get_action_for_finding", side_effect=action):
                result = pipeline._run_rule_first_detection(document)
            assert result["success"]
            email = [finding for finding in result["rule_findings"] if finding.entity_text == "contact@example.com"]
            assert email and all(pipeline.policy_engine.get_action_for_finding(finding) == ActionType.REMOVE for finding in email)
            if mixed or flagged:
                assert any(finding.entity_text == "Trenching" for finding in captured)
                if mixed:
                    assert any("Trenching Inc" in finding.entity_text for finding in captured)
            else:
                assert not captured and result["candidate_verification_count"] == 0
                kept = [finding for finding in result["rule_findings"] if finding.entity_text == "Trenching"]
                assert kept and all(finding.learned_action == ActionType.KEEP for finding in kept)
                assert all(finding.evidence.get("protected_generic_usage") for finding in kept)
            assert not pipeline.learned_lexicon.entries


def test_lexicon_review_batch_matches_individual_decisions_and_is_atomic() -> None:
    from unittest.mock import patch

    document_text = "\n".join(f"Offline Supplier {index} LLC (OS{index})" for index in range(12)) + "\n" + "Source text " * 1000
    records = [{
        "text": f"Offline Supplier {index} LLC", "entity_type": "named_supplier",
        "action": "pseudonymize", "source": "llm", "document_text": document_text,
        "document_id": "first.pdf", "aliases": [f"OS{index}"], "run_id": "first-run",
    } for index in range(12)]
    records += [{**records[0], "document_id": "second.pdf", "run_id": "second-run"},
                {**records[1], "source": "human", "action": "keep"},
                {**records[1], "action": "remove", "run_id": "other-run"},
                {**records[2], "scope": "document"},
                {**records[3], "scope": "project", "project_id": "project-a"}]
    with TemporaryDirectory() as directory:
        individual = LearnedLexicon(Path(directory) / "individual.jsonl")
        expected = [individual.record_decision(**record) for record in records]
        batched = LearnedLexicon(Path(directory) / "batched.jsonl")
        with patch.object(batched, "_save", wraps=batched._save) as saves:
            with patch.object(batched, "document_hash", wraps=batched.document_hash) as hashes:
                assert batched.record_decisions(records) == expected
        assert saves.call_count == 1
        assert sum(call.args == (document_text,) for call in hashes.call_args_list) == 1
        assert batched.entries == individual.entries
        assert batched.path.read_bytes() == individual.path.read_bytes()
        original = batched.path.read_bytes()
        invalid = [{**records[0], "text": "New Supplier LLC"},
                   {**records[0], "scope": "project", "project_id": None}]
        try:
            batched.record_decisions(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid batch must not commit partial history")
        assert batched.path.read_bytes() == original
        assert batched.entries == individual.entries


def test_candidate_review_larger_batches_reuse_legacy_cache_and_preserve_ids() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    policy = {"entity_types": {"named_supplier": {"action": "pseudonymize"}}}
    candidates = [Finding(
        entity_text=f"Offline Supplier {index} LLC", entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.RULE, confidence=0.5,
        context_snippet=f"Manufacturer: Offline Supplier {index} LLC",
    ) for index in range(45)]
    sizes = []

    def response(prompt, _schema):
        items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
        sizes.append(len(items))
        return {"decisions": [{
            "candidate_id": item["candidate_id"], "decision": "sensitive",
            "entity_type": "named_supplier", "action": "pseudonymize",
            "confidence": "high", "reason": "Labeled manufacturer",
        } for item in items]}

    client = SimpleNamespace(deployment_name="batch-test", max_tokens=4000,
                             call_with_retries=Mock(side_effect=response))
    with TemporaryDirectory() as directory:
        legacy = LLMDetector(client, policy, cache_dir=directory)
        expected = legacy.verify_candidates(candidates)
        assert sizes == [10, 10, 10, 10, 5]
        client.call_with_retries.reset_mock()
        client.call_with_retries.side_effect = AssertionError("Paid legacy responses must be reused")
        larger = LLMDetector(client, policy, cache_dir=directory, candidate_batch_size=20)
        actual = larger.verify_candidates(candidates)
        assert client.call_with_retries.call_count == 0
        assert [finding.evidence["candidate_id"] for finding in actual] == list(range(45))
        assert [finding.llm_action for finding in actual] == [finding.llm_action for finding in expected]
    sizes.clear()
    client.call_with_retries.side_effect = response
    client.call_with_retries.reset_mock()
    with TemporaryDirectory() as directory:
        larger = LLMDetector(client, policy, cache_dir=directory, candidate_batch_size=20)
        actual = larger.verify_candidates(candidates)
        assert sizes == [20, 20, 5]
        assert [finding.evidence["candidate_id"] for finding in actual] == list(range(45))
        client.call_with_retries.reset_mock()
        actual = larger.verify_candidates(candidates)
        assert client.call_with_retries.call_count == 0
    sizes.clear()
    client.max_tokens = 1024
    with TemporaryDirectory() as directory:
        limited = LLMDetector(client, policy, cache_dir=directory, candidate_batch_size=20)
        assert limited.candidate_batch_size == 3
        limited.verify_candidates(candidates[:7])
        assert sizes == [3, 3, 1]


def test_candidate_review_recovers_only_omitted_ids_and_reuses_completed_cache() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from spec_redaction.detection.llm_detector import LLMDetector

    candidates = [Finding(
        entity_text=f"Offline Supplier {index} LLC", entity_type="named_supplier",
        source="rule", confidence=0.5,
        context_snippet=f"Manufacturer: Offline Supplier {index} LLC",
    ) for index in range(40)]
    requests, checkpoints = [], []

    def response(prompt, _schema):
        items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
        identifiers = [item["candidate_id"] for item in items]
        requests.append(identifiers)
        if identifiers == list(range(20, 40)):
            items = items[:10]
        return {"decisions": [{
            "candidate_id": item["candidate_id"], "decision": "sensitive",
            "entity_type": "named_supplier", "action": "pseudonymize",
            "confidence": "high", "reason": "Labeled manufacturer", "evidence_text": "",
        } for item in items]}

    client = SimpleNamespace(deployment_name="omission-test", max_tokens=4000,
                             call_with_retries=Mock(side_effect=response))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"},
        }}, cache_dir=directory, candidate_batch_size=20)
        detector.progress_callback = lambda findings, kept: checkpoints.extend(
            finding.evidence["candidate_id"] for finding in findings
        )
        findings = detector.verify_candidates(candidates)
        assert [finding.evidence["candidate_id"] for finding in findings] == list(range(40))
        assert not detector.failures
        assert requests == [list(range(20)), list(range(20, 40)), list(range(30, 40))]
        assert checkpoints == list(range(40))
        requests.clear()
        client.call_with_retries.side_effect = AssertionError("Completed paid decisions must be reused")
        with patch.object(detector.entity_detector.cache, "put", wraps=detector.entity_detector.cache.put) as writes:
            findings = detector.verify_candidates(candidates)
        assert writes.call_count == 0
        assert [finding.evidence["candidate_id"] for finding in findings] == list(range(40))
        assert not detector.failures and not requests


def test_candidate_review_cached_omissions_recover_with_a_bounded_budget() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    candidates = [Finding(
        entity_text=f"Offline Supplier {index} LLC", entity_type="named_supplier",
        source="rule", confidence=0.5,
    ) for index in range(20)]
    requests = []

    def response(prompt, _schema):
        items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
        requests.append([item["candidate_id"] for item in items])
        return {"decisions": [{
            "candidate_id": item["candidate_id"], "decision": "sensitive",
            "entity_type": "named_supplier", "action": "pseudonymize",
            "confidence": "high", "reason": "Named supplier", "evidence_text": "",
        } for item in items]}

    client = SimpleNamespace(deployment_name="bounded-omission-test", max_tokens=4000,
                             call_with_retries=Mock(side_effect=response))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"},
        }}, cache_dir=directory, candidate_batch_size=20)
        assert len(detector.verify_candidates(candidates)) == 20
        cache_path = next(Path(directory).glob("*.json"))
        cached = detector.entity_detector.cache.get(cache_path.stem)
        detector.entity_detector.cache.put(cache_path.stem, {"decisions": cached["decisions"][:10]})
        requests.clear()

        def omitted(prompt, _schema):
            items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
            requests.append([item["candidate_id"] for item in items])
            return {"decisions": []}

        client.call_with_retries.side_effect = omitted
        findings = detector.verify_candidates(candidates)
        assert 1 <= len(requests) <= 3
        assert all(set(identifiers) <= set(range(10, 20)) for identifiers in requests)
        assert all(len(identifiers) <= 10 for identifiers in requests)
        assert [finding.evidence["candidate_id"] for finding in findings] == list(range(10))
        assert len(detector.failures) == 1
        assert detector.failures[0]["candidate_ids"] == list(range(10, 20))


def test_candidate_recovery_preserves_keep_flags_and_rejects_foreign_ids() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    names = ["Acme Construction LLC", "Installer Qualifications", "Review Supplier LLC", "Another Supplier LLC"]
    candidates = [Finding(
        entity_text=name, entity_type="named_supplier", entity_id=f"org_{index}",
        source="rule", confidence=0.5, context_snippet=f"Source: {name}",
    ) for index, name in enumerate(names)]
    requests = []

    def decision(candidate_id):
        return {
            "candidate_id": candidate_id, "decision": "sensitive", "entity_type": "named_supplier",
            "action": "pseudonymize", "confidence": "high", "reason": "Named supplier", "evidence_text": "",
        }

    def response(prompt, schema):
        items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
        identifiers = [item["candidate_id"] for item in items]
        requests.append(identifiers)
        if len(requests) == 1:
            return {"decisions": [decision(0), decision(True), decision(99),
                                   {**decision(0), "decision": "keep", "action": "keep"}]}
        assert schema["properties"]["decisions"]["items"]["properties"]["candidate_id"]["enum"] == identifiers
        result = []
        for identifier in identifiers:
            item = decision(identifier)
            if identifier == 1:
                item.update(decision="keep", entity_type="materials_products", action="keep")
            elif identifier == 2:
                item.update(decision="uncertain", entity_type="project_name", action="flag")
            result.append(item)
        return {"decisions": result}

    client = SimpleNamespace(deployment_name="mixed-recovery-test", max_tokens=4000,
                             call_with_retries=Mock(side_effect=response))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"}, "materials_products": {"action": "keep"},
            "project_name": {"action": "pseudonymize"},
        }}, cache_dir=directory, cache_enabled=False, candidate_batch_size=4)
        findings = detector.verify_candidates(candidates)
    assert requests == [list(range(4)), [1, 2], [3]]
    assert not detector.failures
    assert [finding.evidence["candidate_id"] for finding in findings] == [0, 2, 3]
    assert [item["candidate_id"] for item in detector.considered_but_kept] == [1]
    assert findings[0].entity_id == "org_0" and findings[0].llm_action == ActionType.PSEUDONYMIZE
    assert findings[1].entity_type == "named_supplier" and findings[1].entity_id is None
    assert findings[1].llm_action == ActionType.FLAG
    assert findings[2].entity_id == "org_3" and findings[2].llm_action == ActionType.PSEUDONYMIZE


def test_candidate_review_requests_compact_source_evidence() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    client = SimpleNamespace(deployment_name="source-schema-test", call_with_retries=Mock(
        return_value={"decisions": [{
            "candidate_id": 0, "decision": "sensitive", "entity_type": "named_supplier",
            "action": "pseudonymize", "confidence": "high", "reason": "Named manufacturer",
            "evidence_text": "",
        }]},
    ))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"},
        }}, cache_dir=directory, cache_enabled=False)
        detector.verify_candidates([Finding(
            entity_text="Offline Supplier 0 LLC", entity_type="named_supplier",
            source="rule", confidence=0.5,
        )])
    prompt, schema = client.call_with_retries.call_args.args
    properties = schema["properties"]["decisions"]["items"]
    assert "evidence_text" in properties["required"]
    assert "evidence_text" in prompt
    assert "independently" in prompt


def test_candidate_review_reuses_pre_upgrade_v1_cache() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    client = SimpleNamespace(deployment_name="legacy-source-test", max_tokens=4000,
                             call_with_retries=Mock(side_effect=AssertionError("No paid cache rerun")))
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {
            "named_supplier": {"action": "pseudonymize"},
        }}, cache_dir=directory, candidate_batch_size=20)
        detector.entity_detector.cache.put(
            "479ad034aa3566e40f5857405bf744bbea79d40130aab619ff1bc55faa169cf3",
            {"decisions": [{
                "candidate_id": 0, "decision": "sensitive", "entity_type": "named_supplier",
                "action": "pseudonymize", "confidence": "high", "reason": "Labeled manufacturer",
            }]},
        )
        findings = detector.verify_candidates([Finding(
            entity_text="Offline Supplier 0 LLC", entity_type="named_supplier",
            source="rule", confidence=0.5, context_snippet="Manufacturer: Offline Supplier 0 LLC",
        )])
    client.call_with_retries.assert_not_called()
    assert len(findings) == 1 and findings[0].llm_action == ActionType.PSEUDONYMIZE


def test_candidate_review_does_not_inflate_prompt_payload() -> None:
    import json
    from types import SimpleNamespace
    from spec_redaction.detection.llm_detector import LLMDetector

    prompt_sizes = []

    def response(prompt, _schema):
        items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
        prompt_sizes.append(len(prompt.encode("utf-8")))
        return {"decisions": [{
            "candidate_id": item["candidate_id"], "decision": "sensitive", "entity_type": "named_supplier",
            "action": "pseudonymize", "confidence": "high", "reason": "Labeled manufacturer", "evidence_text": "",
        } for item in items]}

    client = SimpleNamespace(deployment_name="payload-test", max_tokens=4000, call_with_retries=response)
    candidates = [Finding(
        entity_text=f"Offline Supplier {index} LLC", entity_type="named_supplier", source="rule",
        confidence=0.5, context_snippet=f"Manufacturer: Offline Supplier {index} LLC",
    ) for index in range(1000)]
    with TemporaryDirectory() as directory:
        detector = LLMDetector(client, {"entity_types": {"named_supplier": {"action": "pseudonymize"}}},
                               cache_dir=directory, cache_enabled=False, candidate_batch_size=20)
        assert len(detector.verify_candidates(candidates)) == 1000
    assert len(prompt_sizes) == 50
    assert sum(prompt_sizes) < 379120


def test_generic_mapping_examples_survive_normal_and_blackout_pdf_runs() -> None:
    import json
    import shutil
    from unittest.mock import patch
    import pymupdf
    import yaml

    generic_terms = set("""Geotechnical Investigation
FORMED METAL FABRICATIONS
OVERHEAD COILING GRILLES
SOLID SURFACING FABRICATIONS
Installer Qualifications
Approved Applicator
Fabricator Qualifications
Manufacturer's Field Service
METAL WALL RAINSCREEN SYSTEM
CLOSEOUT SUBMITTALS
Geotechnical Report
Installer Certificates
MAINTENANCE AND WARRANTIES
Manufacturer's Standard Schematic Drawings
Sample Warranties
Special Installer's Warranty
Web-Based Project Software
TILING
Special Manufacturer's Warranty
Erector Qualifications
Manufacturer's Nameplates
Basis-of-Design Product
The entity named as such in the Agreement
Manufacturer's Joint
Manufacturer's Warranty
SEALANT MANUFACTURERS
For Installer.
Installing Company
Architect's Selection
Engineer's Selection
Proposer
Carpet-to-Concrete
Electronic Conductance Leak Detection
L-Bead
LC-Bead
Pre-formed Loop Wire
Fireman's Service
Grouting
Hoistway Lighting
Lead-in Cable
Non-Factory End Lap
Non-Rated Access Door
Silencers
Gypsum
Aluminum Storefront System
Concrete Slab Embeds
Cutout Letters
Lockset
MegaOhms
Pair HM Rated Storeroom Doors
Tamperproof
Tensile Insert
Volt DC MegOhm
Synthetic Solid Surfacing Material
Architect. Engrave
Field Touch-up
OR BY TELEPHONING
Pronged
Uppermost
Basis-
Factory-paint
Basis-of-Design""".splitlines())
    generic_labels = {
        "Basis-of-Design", "Basis-of-Design Product", "Basis-",
        "The entity named as such in the Agreement",
    }
    companies = {"Acme Construction LLC", "Hilti", "Watry Design, Inc."}
    human_company = "Human Confirmed Supplier LLC"

    class ClientStub:
        deployment_name = "semantic-test"
        api_version = "offline-test"

        def __init__(self):
            self.reviewed = []
            self.calls = 0

        def reset_usage(self):
            pass

        def usage_snapshot(self):
            return {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                    "api_calls": 0, "missing_usage_responses": 0}

        def call_with_retries(self, prompt, _schema):
            self.calls += 1
            items, _end = json.JSONDecoder().raw_decode(prompt.split("Candidates:\n", 1)[1])
            decisions = []
            for item in items:
                term = item["candidate"]
                self.reviewed.append(term)
                assert term in generic_terms | companies, term
                sensitive = term in companies | generic_labels
                decisions.append({
                    "candidate_id": item["candidate_id"],
                    "decision": "sensitive" if sensitive else "keep",
                    "entity_type": "named_supplier" if sensitive else "materials_products",
                    "action": "pseudonymize" if sensitive else "keep",
                    "confidence": "high", "reason": "Named company" if sensitive else "Generic specification wording",
                    "evidence_text": item["context"],
                })
            return {"decisions": decisions}

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = root / "configs"
        config.mkdir()
        for name in ("policy.yaml", "rules.yaml"):
            shutil.copy2(ROOT / "configs" / name, config / name)
        settings = yaml.safe_load((ROOT / "configs/settings.yaml").read_text(encoding="utf-8"))
        settings["detection"].update(rule_first_enabled=True, semantic_identity_enabled=False,
                                     ocr_identity_images=False, visual_identity_enabled=False)
        settings["safety"]["autonomous_repair_max_attempts"] = 0
        settings["paths"] = {key: str(root / key) for key in settings["paths"]}
        settings["paths"]["llm_costing_csv"] = str(root / "usage.csv")
        (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        source = root / "source.pdf"
        lines = sorted(generic_terms | companies | {human_company}) + ["Installer Qualifications"]
        with pymupdf.open() as pdf:
            for page_start in range(0, len(lines), 25):
                page = pdf.new_page()
                for position, line in enumerate(lines[page_start:page_start + 25]):
                    page.insert_text((72, 72 + position * 24), line, fontsize=11)
            pdf.save(source)

        client = ClientStub()
        with patch("spec_redaction.pipeline.LLMClient", return_value=client):
            pipeline = RedactionPipeline(str(config))
        entities = [{"id": f"test_org_{position}", "canonical": term, "aliases": [],
                     "entity_type": "owner_client_name" if term.startswith("The entity named") else "named_supplier"}
                    for position, term in enumerate(sorted(generic_terms | companies | {human_company}))]
        pipeline.profiler.cached_profile = lambda _document: {"entities": entities}
        pipeline.pseudonymizer.get_pseudonym("Manufacturer's Warranty", EntityType.NAMED_SUPPLIER)
        for label in sorted(generic_labels):
            entity_type = EntityType.OWNER_CLIENT_NAME if label.startswith("The entity named") else EntityType.NAMED_SUPPLIER
            pipeline.pseudonymizer.get_pseudonym(label, entity_type)
        old_forward = dict(pipeline.pseudonymizer.forward_map)
        old_reverse = dict(pipeline.pseudonymizer.reverse_map)
        for document_id in ("earlier-a.pdf", "earlier-b.pdf"):
            for term in generic_labels | {"Geotechnical Investigation"}:
                entity_type = "owner_client_name" if term.startswith("The entity named") else "named_supplier"
                pipeline.learned_lexicon.record_decision(
                    term, entity_type, "pseudonymize", source="llm",
                    document_text="earlier specification", document_id=document_id,
                )
        pipeline.learned_lexicon.record_decision(
            human_company, "named_supplier", "pseudonymize", source="human",
            document_text="earlier specification",
        )
        output = root / "normal.pdf"
        result = pipeline.process_document(str(source), str(output), mode="autonomous")
        assert result["success"], result.get("errors")
        assert result["stages"]["verification"]["success"], result["stages"]["verification"]
        with pymupdf.open(output) as pdf:
            output_text = "\n".join(page.get_text() for page in pdf)
        assert all(term in output_text for term in generic_terms)
        assert all(company not in output_text for company in companies | {human_company})
        from spec_redaction.detection.supplier_candidates import is_generic_supplier_candidate
        from spec_redaction.llm.hardening import is_generic_party_phrase

        excluded = {term for term in generic_terms
                if is_generic_supplier_candidate(term) or is_generic_party_phrase(term)}
        assert set(client.reviewed) == (generic_terms - excluded) | companies
        assert len(client.reviewed) == len(set(client.reviewed))
        assert all(pipeline.pseudonymizer.forward_map[key] == value for key, value in old_forward.items())
        new_values = {value for key, value in pipeline.pseudonymizer.reverse_map.items() if key not in old_reverse}
        assert new_values == companies | {human_company}, new_values

        calls = client.calls
        mapping_path = Path(settings["paths"]["intermediate_dir"]) / "pseudonym_mapping.json"
        mapping_before = mapping_path.read_bytes()
        blackout = root / "blackout.pdf"
        result = pipeline.process_document(str(source), str(blackout), mode="autonomous", redaction_style="blackout")
        assert result["success"], result.get("errors")
        with pymupdf.open(blackout) as pdf:
            blackout_text = "\n".join(page.get_text() for page in pdf)
        assert all(term in blackout_text for term in generic_terms)
        assert all(company not in blackout_text for company in companies | {human_company})
        assert mapping_path.read_bytes() == mapping_before
        assert client.calls == calls


def test_labeled_bod_and_site_address_rules_emit_span_findings() -> None:
    text = (
        "Basis of Design: DensShield Tile Backer\n"
        "Project Address: 123 Main Street, Seattle, WA 98101"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(
        _document(text)
    )
    assert any(finding.entity_type == EntityType.BASIS_OF_DESIGN for finding in findings)
    assert any(finding.entity_type == EntityType.SITE_ADDRESS for finding in findings)

    aliases = RuleDetector(str(ROOT / "configs" / "rules.yaml"))._detect_explicit_aliases(
        _document(
            "California Expanded Metal Products Co. (CEMCO) supplies CEMCO products"
        )
    )
    assert len(aliases) == 2
    assert all(
        finding.entity_id == "org_california_expanded_metal_products"
        for finding in aliases
    )


def test_numbered_possessive_party_labels_propagate_exact_names() -> None:
    document = _document(
        "B.\n\u200bOwner's\u200b Name: \u00a0\u200bAlexandria Real Estate Equities\u200b.\n"
        "Alexandria Real Estate Equities requires submittals.\n"
        "C. Architect's Name: DGA."
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    owners = [
        finding for finding in findings
        if finding.entity_type == EntityType.OWNER_CLIENT_NAME
        and finding.entity_text == "Alexandria Real Estate Equities"
    ]
    assert owners
    assert {span.block_number for finding in owners for span in finding.spans} == {1, 2}
    assert any(
        finding.entity_type == EntityType.ARCHITECT_FIRM_NAME
        and finding.entity_text == "DGA"
        for finding in findings
    )


def test_cover_identity_profile_discovers_names_places_and_numbers() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.detection.propagator import AliasPropagator

    class ClientStub:
        deployment_name = "test"

        def __init__(self):
            self.calls = 0
            self.failures = []
            self.considered_but_kept = []

        def verify_candidates(self, candidates, document_context=None):
            assert not any(candidate.entity_text == "Dallas, Texas" for candidate in candidates)
            return []

        def call_with_retries(self, prompt, _schema):
            self.calls += 1
            assert "Perkins&Will Project Number: 141526.000" in prompt
            assert "Dallas, Texas" in prompt
            assert "FOURTH_PAGE_SENTINEL" not in prompt
            return {
                "entities": [
                    {"canonical": "Perkins&Will", "entity_type": "architect_firm_name", "aliases": []},
                    {"canonical": "Dallas, Texas", "entity_type": "site_address", "aliases": []},
                    {"canonical": "141526.000", "entity_type": "project_number", "aliases": []},
                    {"canonical": "Architect's Name", "entity_type": "architect_firm_name", "aliases": []},
                ],
            }

    document = _document(
        "PROJECT MANUAL\n90% Progress Set\n17 July 2026\n"
        "Dallas, Texas\nPerkins&Will Project Number: 141526.000\n"
        "Architect's Name\nPerkins&Will\nFOURTH_PAGE_SENTINEL"
    )
    document.page_count = 4
    for span in document.spans:
        if span.block_number >= 6:
            span.page_number = 4
    with TemporaryDirectory() as directory:
        client = ClientStub()
        profiler = DocumentProfiler(client, {}, directory)
        profile = profiler.profile_identity(document, max_chars=2000)
        assert len(profile["entities"]) == 3
        cached = profiler.profile_identity(document, max_chars=2000)
        fields = ["canonical", "entity_type", "id", "aliases"]
        assert [
            {field: entity.get(field) for field in fields} for entity in cached["entities"]
        ] == [
            {field: entity.get(field) for field in fields} for entity in profile["entities"]
        ]
        assert client.calls == 1
        findings = AliasPropagator().propagate(document, profile)
        assert {finding.entity_text for finding in findings} == {
            "Perkins&Will", "Dallas, Texas", "141526.000",
        }
        firms = [finding for finding in findings if finding.entity_text == "Perkins&Will"]
        assert {span.page_number for finding in firms for span in finding.spans} == {1, 4}
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {"detection": {
            "rule_first_enabled": True,
            "semantic_identity_enabled": True,
            "semantic_identity_max_chars": 2000,
        }}
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.learned_lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        pipeline.profiler = profiler
        pipeline.alias_propagator = AliasPropagator()
        pipeline.llm_detector = client
        pipeline.policy_engine = PolicyEngine(
            str(ROOT / "configs" / "policy.yaml"),
            str(ROOT / "configs" / "rules.yaml"),
            str(ROOT / "configs" / "settings.yaml"),
        )
        detected = pipeline._run_detection(document)
        assert detected["success"], detected
        assert {finding.entity_text for finding in detected["profile_findings"]} == {
            "Perkins&Will", "Dallas, Texas", "141526.000",
        }
        assert client.calls == 1


def test_explicit_project_number_labels_target_only_complete_values() -> None:
    document = _document(
        "Perkins&Will Project Number: 141526.000\n"
        "DGA Project #23187\nProject No. ABC-2026\nASTM C 840"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    numbers = [finding for finding in findings if finding.entity_type == EntityType.PROJECT_NUMBER]
    assert {finding.entity_text for finding in numbers} == {"141526.000", "23187", "ABC-2026"}
    assert not any(
        "Project" in span.text or "Number" in span.text or "Perkins" in span.text
        for finding in numbers for span in finding.spans
    )


def test_toc_titles_resist_misclassified_suppliers_without_exempting_identities() -> None:
    from unittest.mock import Mock
    from spec_redaction.detection.supplier_candidates import generic_technical_locations

    document = _document(
        "TABLE OF CONTENTS\n012300 Alternates\n013300 Submittal Procedures\n"
        "014339 Mockups\n075000 AtlasRoof 2000\n099900 Mockups Manufacturing LLC\n"
        "Project Name: Harbor Lab\nManufacturer: Mockups\n012100 Allowances"
    )
    document.page_count = 2
    for span in document.spans:
        span.page_number = 2
    occurrences = {
        block: [span for span in document.spans if span.block_number == block][1:]
        for block in (1, 2, 3, 4, 5, 8)
    }
    body_mockups = [span for span in document.spans
                    if span.block_number == 7 and span.text == "Mockups"]
    findings = [Finding(
        entity_text="Alternates", entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.RULE, confidence=1.0,
        learned_action=ActionType.PSEUDONYMIZE, spans=occurrences[1],
        occurrences=[occurrences[1]], evidence={"lexicon_source": "llm"},
    ), Finding(
        entity_text="Submittal Procedures", entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.LLM, confidence=1.0,
        llm_action=ActionType.PSEUDONYMIZE, spans=occurrences[2],
        occurrences=[occurrences[2]],
    ), Finding(
        entity_text="Mockups", entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.LLM, confidence=1.0,
        llm_action=ActionType.PSEUDONYMIZE,
        spans=occurrences[3] + body_mockups,
        occurrences=[occurrences[3], body_mockups],
    )]
    for block, entity_type in ((4, EntityType.BASIS_OF_DESIGN), (5, EntityType.NAMED_SUPPLIER)):
        findings.append(Finding(
            entity_text=" ".join(span.text for span in occurrences[block]),
            entity_type=entity_type, source=DetectionSource.LLM, confidence=1.0,
            llm_action=ActionType.PSEUDONYMIZE, spans=occurrences[block],
            occurrences=[occurrences[block]],
        ))
    project = [span for span in document.spans if span.block_number == 6][-2:]
    findings.extend([Finding(
        entity_text="Harbor Lab", entity_type=EntityType.PROJECT_NAME,
        source=DetectionSource.LLM, confidence=1.0, llm_action=ActionType.PSEUDONYMIZE,
        spans=project, occurrences=[project],
    ), Finding(
        entity_text="Allowances", entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.RULE, confidence=1.0, learned_action=ActionType.REMOVE,
        spans=occurrences[8], occurrences=[occurrences[8]],
        evidence={"lexicon_source": "human"},
    )])
    preserved = PolicyEngine.preserve_masterformat_headings(findings, document)
    assert {finding.entity_text for finding in preserved} == {
        "Mockups", "AtlasRoof 2000", "Mockups Manufacturing LLC", "Harbor Lab", "Allowances",
    }
    remaining_mockups = next(finding for finding in preserved if finding.entity_text == "Mockups")
    assert remaining_mockups.spans == body_mockups
    assert remaining_mockups.occurrences == [body_mockups]
    assert findings[2].spans == occurrences[3] + body_mockups
    protected = generic_technical_locations(document, findings)
    assert all((span.page_number, span.start_char, span.end_char) in protected
               for block in (1, 2, 3) for span in occurrences[block])
    assert not any((span.page_number, span.start_char, span.end_char) in protected
                   for spans in (body_mockups, occurrences[4], occurrences[5], occurrences[8], project)
                   for span in spans)
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
    pipeline.policy_engine = PolicyEngine()
    pipeline._learn_confirmed_decisions = Mock()
    pipeline._checkpoint_detected_decisions(document, findings, [])
    learned = pipeline._learn_confirmed_decisions.call_args.args[1]
    assert {cluster.canonical_text for cluster in learned} == {
        "Mockups", "Mockups Manufacturing LLC", "Harbor Lab",
    }
    assert pipeline.policy_engine.get_action_for_finding(findings[3]) == ActionType.FLAG
    assert next(cluster for cluster in learned if cluster.canonical_text == "Mockups").spans == body_mockups


def test_actual_toc_titles_survive_supplier_errors_and_preserve_pixels() -> None:
    import pymupdf
    from unittest import SkipTest
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    original = ROOT / "data/input/ACLS PG1 100% DD Specifications.pdf"
    if not original.exists():
        raise SkipTest("Optional ACLS specification PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "toc.pdf"
        output = Path(directory) / "toc-redacted.pdf"
        with pymupdf.open(original) as original_pdf, pymupdf.open() as page_pdf:
            page_pdf.insert_pdf(original_pdf, from_page=3, to_page=3)
            page_pdf.save(source)
        document = extract_text_with_coordinates(str(source), detect_graphics=False)
        headings = ("Alternates", "Submittal Procedures", "Mockups")
        lines = {}
        for span in document.spans:
            lines.setdefault((span.block_number, span.line_number), []).append(span)
        findings = []
        for heading in headings:
            occurrences = [spans for spans in lines.values()
                           if " ".join(span.text for span in spans).strip() == heading]
            assert len(occurrences) == 1
            spans = occurrences[0]
            findings.append(Finding(
                entity_text=heading, entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.LLM, confidence=1.0, llm_action=ActionType.PSEUDONYMIZE,
                spans=spans, occurrences=[spans],
            ))
        number = next(span for span in document.spans if "17-024" in span.text)
        findings.append(Finding(
            entity_text=number.text, entity_type=EntityType.PROJECT_NUMBER,
            source=DetectionSource.LLM, confidence=1.0, llm_action=ActionType.REMOVE,
            spans=[number], occurrences=[[number]],
        ))
        preserved = PolicyEngine.preserve_masterformat_headings(findings, document)
        assert len(preserved) == 1 and preserved[0].entity_type == EntityType.PROJECT_NUMBER
        cluster = EntityCluster(
            cluster_id="project", canonical_text=number.text, variants=[number.text],
            entity_type=EntityType.PROJECT_NUMBER, confidence=1.0,
            proposed_action=ActionType.REMOVE, spans=[number], occurrences=[[number]],
            total_occurrences=1, pages=[1],
        )
        result = Redactor().redact_document(str(source), str(output), [cluster], [{
            "cluster_id": "project", "action": "remove",
        }])
        assert result["success"], result
        with pymupdf.open(source) as before, pymupdf.open(output) as after:
            assert "17-024" not in after[0].get_text()
            for heading in headings:
                rectangle = before[0].search_for(heading)[0]
                assert heading in after[0].get_text(clip=rectangle + (-1, -1, 1, 1))
                assert before[0].get_pixmap(clip=rectangle).samples == after[0].get_pixmap(clip=rectangle).samples


def test_masterformat_headings_resist_learned_technical_removals() -> None:
    document = _document(
        "DIVISION 23 - HEATING, VENTILATING, AND AIR-CONDITIONING (HVAC) - Harbor Lab\n"
        "Project Name: Harbor Lab\nVENTILATING\nSECTION 011000 SUMMARY\nPART 1 GENERAL"
    )
    heading_vent = [span for span in document.spans
                    if span.block_number == 0 and span.text == "VENTILATING,"]
    body_vent = [span for span in document.spans if span.block_number == 2]
    stale = Finding(
        entity_text="VENTILATING", entity_type=EntityType.MATERIALS_PRODUCTS,
        source=DetectionSource.RULE, confidence=1.0, learned_action=ActionType.REMOVE,
        spans=heading_vent + body_vent, occurrences=[heading_vent, body_vent],
    )
    findings = [stale]
    for block, words, entity_type in [
        (0, {"AND", "AIR-CONDITIONING"}, EntityType.MATERIALS_PRODUCTS),
        (3, {"SUMMARY"}, EntityType.MATERIALS_PRODUCTS),
        (4, {"GENERAL"}, EntityType.EXECUTION_REQUIREMENTS),
    ]:
        spans = [span for span in document.spans if span.block_number == block and span.text in words]
        findings.append(Finding(
            entity_text=" ".join(span.text for span in spans), entity_type=entity_type,
            source=DetectionSource.LLM, confidence=1.0, llm_action=ActionType.REMOVE,
            spans=spans, occurrences=[spans],
        ))
    names = [[span for span in document.spans if span.block_number == block][-2:]
             for block in [0, 1]]
    findings.append(Finding(
        entity_text="Harbor Lab", entity_type=EntityType.PROJECT_NAME,
        source=DetectionSource.RULE, confidence=1.0,
        spans=[span for occurrence in names for span in occurrence], occurrences=names,
    ))
    preserved = PolicyEngine.preserve_masterformat_headings(findings, document)
    assert len(preserved) == 2
    assert preserved[0].entity_text == "VENTILATING"
    assert preserved[0].spans == body_vent
    assert preserved[0].occurrences == [body_vent]
    assert preserved[1].entity_text == "Harbor Lab"
    assert {span.block_number for span in preserved[1].spans} == {0, 1}
    assert len(stale.spans) == 2


def test_project_number_profiles_exclude_header_field_labels() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.pseudonymize.mapper import Pseudonymizer

    values = [
        ("WDI Project #17-024", "17-024"),
        ("PROJECT NUMBER: 141526.000", "141526.000"),
        ("Acme Proj No. A-200", "A-200"),
    ]
    text = "\n".join(value for value, _ in values)
    profile = DocumentProfiler._validate({"entities": [{
        "canonical": value, "entity_type": "project_number",
        "id": "legacy_" + expected,
        "aliases": [value, expected],
    } for value, expected in values]}, text)
    assert {entity["canonical"] for entity in profile["entities"]} == {
        expected for _, expected in values
    }
    assert all(entity["aliases"] == [entity["canonical"]] for entity in profile["entities"])
    assert all(entity.get("id") is None for entity in profile["entities"])
    with TemporaryDirectory() as directory:
        mapper = Pseudonymizer(mapping_file_path=str(Path(directory) / "mapping.json"))
        number = mapper.get_pseudonym("17-024", EntityType.PROJECT_NUMBER)
        legacy = mapper.get_pseudonym(values[0][0], EntityType.PROJECT_NUMBER, "legacy_17-024")
        entity = next(entity for entity in profile["entities"] if entity["canonical"] == "17-024")
        chosen = mapper.get_pseudonym(entity["canonical"], EntityType.PROJECT_NUMBER, entity.get("id"))
        assert chosen == number
        mapper.register_pseudonym("17-024", EntityType.PROJECT_NUMBER, chosen)
        assert mapper.get_pseudonym(values[0][0], EntityType.PROJECT_NUMBER, "legacy_17-024") == legacy


def test_identity_profile_samples_repeated_headers_beyond_front_matter() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.detection.propagator import AliasPropagator

    class ClientStub:
        deployment_name = "test"

        def call_with_retries(self, prompt, _schema):
            sample = prompt.split("DOCUMENT TEXT:\n", 1)[1]
            assert len(sample) <= 1000
            assert sample.count("Harbor Lab Expansion") == 1
            assert "REPEATED HEADERS/FOOTERS:" in sample
            assert "LATER_PAGE_BODY_SENTINEL" not in sample
            return {"entities": [{
                "canonical": "Harbor Lab Expansion", "entity_type": "project_name", "aliases": [],
            }]}

    document = _document(
        "PROJECT MANUAL\n" + "cover technical content " * 90 +
        "\nHarbor Lab Expansion\nLATER_PAGE_BODY_SENTINEL\nHarbor Lab Expansion"
    )
    document.page_count = 5
    document.page_heights = [792.0] * 5
    for span in document.spans:
        if span.block_number in {2, 4}:
            span.page_number = 4 if span.block_number == 2 else 5
            span.bbox = [72, 40, 220, 52]
        elif span.block_number == 3:
            span.page_number = 4
            span.bbox = [72, 300, 220, 312]
    with TemporaryDirectory() as directory:
        profile = DocumentProfiler(ClientStub(), {}, directory).profile_identity(document, max_chars=1000)
    findings = AliasPropagator().propagate(document, profile)
    assert {span.page_number for finding in findings for span in finding.spans} == {4, 5}


def test_header_project_identity_rules_preserve_generic_labels() -> None:
    document = _document(
        "WDI Project #17-024\nAcme Research Project Number: Q-2048\n"
        "Project Name: North Campus Laboratory\nTABLE OF CONTENTS\n"
        "SECTION 011000 SUMMARY\nASTM C 840"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml"))._detect_repeated_furniture(document)
    identities = [finding for finding in findings
                  if finding.entity_type == EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS]
    assert {finding.entity_text for finding in identities} == {
        "WDI", "Acme Research", "North Campus Laboratory",
    }
    assert all("Project" not in " ".join(span.text for span in finding.spans)
               for finding in identities)
    assert {span.block_number for finding in identities for span in finding.spans} == {0, 1, 2}


def test_repeated_address_backed_identity_is_not_generic_furniture() -> None:
    document = _document("\n".join(
        line for _ in range(3) for line in (
            "314 Cedar", "314 Cedar Avenue, San Carlos, CA 94070",
            "314 Concrete", "SECTION 31 23 33 EARTHWORK", "Page 12",
        )
    ))
    document.page_count = 3
    document.page_heights = [792.0] * 3
    for span in document.spans:
        span.page_number = span.block_number // 5 + 1
        span.bbox = [72, 750, 220, 762]
    detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
    findings = detector.detect(document)
    protected_identities = [finding for finding in findings
                            if finding.evidence.get("address_backed_header")]
    assert len(protected_identities) == 1
    identity = protected_identities[0]
    assert identity.entity_text == "314 Cedar"
    assert identity.entity_type == EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS
    assert {span.page_number for span in identity.spans} == {1, 2, 3}
    assert all(span.text in {"314", "Cedar"} for span in identity.spans)
    assert identity.rule_auto_eligible
    engine = PolicyEngine()
    assert engine.get_action_for_finding(identity) == ActionType.REMOVE
    furniture = [finding for finding in findings
                 if finding.entity_type == EntityType.HEADERS_FOOTERS]
    assert {finding.entity_text for finding in furniture} >= {
        "314 Concrete", "SECTION 31 23 33 EARTHWORK", "Page 12",
    }
    assert all(engine.get_action_for_finding(finding) == ActionType.KEEP for finding in furniture)
    assert not any(finding.evidence.get("address_backed_header")
                   for finding in detector.detect(_document("314 Cedar\n314 Cedar")))
    varying_number = document.model_copy(deep=True)
    for span in varying_number.spans:
        if span.block_number == 5 and span.text == "314":
            span.text = "315"
    bounded = [finding for finding in detector.detect(varying_number)
               if finding.evidence.get("address_backed_header")]
    assert {finding.entity_text for finding in bounded} == {"314 Cedar"}
    assert {span.page_number for finding in bounded for span in finding.spans} == {1, 3}


def test_front_matter_city_rule_propagates_without_llm() -> None:
    document = _document(
        "Specifications\nPARKING GARAGE-1\nSan Carlos\nReading\nMobile\n"
        "Deliver materials to San Carlos."
    )
    document.page_count = 4
    for span in document.spans:
        if span.block_number == 5:
            span.page_number = 4
    detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
    findings = detector._detect_site_addresses(document)
    cities = [finding for finding in findings if finding.evidence.get("standalone_city")]
    assert len(cities) == 2
    assert {span.page_number for finding in cities for span in finding.spans} == {1, 4}
    assert {finding.entity_text for finding in cities} == {"San Carlos"}
    assert not detector._detect_site_addresses(_document("PART 1 - GENERAL\nSan Carlos"))


def test_identity_profile_includes_standalone_project_city() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.detection.propagator import AliasPropagator

    class ClientStub:
        deployment_name = "test"

        def call_with_retries(self, prompt, _schema):
            assert "Standalone city names" in prompt
            assert "suite, unit, or floor" in prompt
            return {"entities": [{
                "canonical": "San Carlos", "entity_type": "site_address", "aliases": [],
            }]}

    document = _document("Specifications\nPARKING GARAGE-1\nSan Carlos\nSan Carlos")
    with TemporaryDirectory() as directory:
        profile = DocumentProfiler(ClientStub(), {}, directory).profile_identity(document)
    assert len(profile["entities"]) == 1
    findings = AliasPropagator().propagate(document, profile)
    assert len(findings) == 2
    assert all(finding.entity_type == EntityType.SITE_ADDRESS for finding in findings)
    assert {span.block_number for finding in findings for span in finding.spans} == {2, 3}


def test_postal_addresses_include_inline_and_multiline_suites() -> None:
    addresses = [
        "1700 Owens Street, Suite 590\nSan Francisco, CA 94158",
        "2099 Gateway Place, Suite 550\nSan Jose, California 95110",
        "17310 Red Hill Avenue, Suite 100\nIrvine, CA 92614",
        "5050 Quorum Drive, Suite 700\nDallas, TX 75254",
        "123 Main Street\nSuite B-2\nSeattle, WA 98101",
        "80 Main Avenue, Ste. 5B\nAustin, Texas 78701",
    ]
    document = _document("\n".join(addresses) + "\nTest suite 100 is required.")
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml"))._detect_site_addresses(document)
    postal = [finding for finding in findings if finding.evidence.get("postal_address")]
    assert {finding.entity_text for finding in postal} == {
        " ".join(address.split()) for address in addresses
    }
    assert all("Suite" in " ".join(span.text for span in finding.spans)
               or "Ste." in " ".join(span.text for span in finding.spans)
               for finding in postal)


def test_website_rules_include_bare_www_addresses() -> None:
    document = _document(
        "www.watrydesign.com\nWWW.example.org/path?x=1\n"
        "https://example.net/path\nplans@www.example.com"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    websites = {finding.entity_text for finding in findings
                if finding.entity_type == EntityType.WEBSITE_URL}
    assert websites == {
        "www.watrydesign.com", "WWW.example.org/path?x=1", "https://example.net/path",
    }


def test_index_dates_are_preserved_by_occurrence() -> None:
    from spec_redaction.models.document import ZoneType

    document = _document(
        "17 July 2026\nTABLE OF CONTENTS\n17 July 2026\nINDEX OF ISSUES\n"
        "17 July 2026\n21 May 2026\n17 July 2026\n17 July 2026\n"
        "Prepare a table of contents for the manual.\nIssue Date: 17 July 2026\n"
        "141526.000"
    )
    document.page_count = 3
    document.page_heights = [792.0] * 3
    positions = {0: 220, 1: 150, 2: 40, 3: 200, 4: 260, 5: 300,
                 6: 690, 7: 770, 8: 180, 9: 220, 10: 335}
    for span in document.spans:
        block = span.block_number
        span.page_number = 1 if block == 0 else (3 if block in {8, 9} else 2)
        span.bbox = [72, positions[block], 150, positions[block] + 10]
        span.zone = ZoneType.HEADER if block == 2 else (
            ZoneType.FOOTER if block == 7 else ZoneType.BODY
        )
    occurrences = [
        [span for span in document.spans if span.block_number == block][-3:]
        for block in [0, 2, 4, 6, 7, 9]
    ]
    findings = [Finding(
        entity_text="17 July 2026", entity_type=entity_type,
        source=DetectionSource.LLM, confidence=0.99,
        spans=[span for occurrence in occurrences for span in occurrence],
        occurrences=occurrences, llm_action=ActionType.REMOVE,
    ) for entity_type in [EntityType.DATES_IDENTIFYING, EntityType.REVISION_DATES,
                          EntityType.HEADER_FOOTER_REVISION_INFO]]
    safe_date = [span for span in document.spans if span.block_number == 5]
    findings.append(Finding(
        entity_text="21 May 2026", entity_type=EntityType.REVISION_DATES,
        source=DetectionSource.RULE, confidence=0.99,
        spans=safe_date, occurrences=[safe_date],
    ))
    project_number = [span for span in document.spans if span.block_number == 10]
    findings.append(Finding(
        entity_text="141526.000", entity_type=EntityType.PROJECT_NUMBER,
        source=DetectionSource.RULE, confidence=0.99,
        spans=project_number, occurrences=[project_number],
    ))
    preserved = PolicyEngine.preserve_index_dates(findings, document)
    assert len(preserved) == 4
    for finding in preserved[:3]:
        assert {span.block_number for span in finding.spans} == {0, 2, 7, 9}
        assert len(finding.occurrences) == 4
    assert preserved[-1].entity_text == "141526.000"
    assert len(findings[0].occurrences) == 6


def test_revision_identifiers_do_not_capture_generic_prose() -> None:
    document = _document(
        "This revision will be reviewed.\nThe submission must be reviewable.\n"
        "Revision A\nRev. 02\nRevision 2026-07-17"
    )
    hits = [
        (1, " ".join(span.text for span in document.spans if span.block_number == block),
         [span for span in document.spans if span.block_number == block])
        for block in range(5)
    ]
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml"))._detect_sensitive_furniture_parts(hits)
    revisions = [finding.entity_text for finding in findings if finding.entity_type == EntityType.HEADER_FOOTER_REVISION_INFO]
    assert set(revisions) == {"Revision A", "Rev. 02", "Revision 2026-07-17"}


def test_city_state_locations_do_not_require_zip_codes() -> None:
    document = _document("Dallas, Texas\nDALLAS, TX 75201\nReading is a good test.")
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    locations = [finding for finding in findings if finding.entity_type == EntityType.SITE_ADDRESS]
    assert {finding.entity_text for finding in locations} == {"Dallas, Texas", "DALLAS, TX 75201"}


def test_ocr_logo_redaction_removes_pixels_without_changing_other_images() -> None:
    import pymupdf
    from unittest.mock import patch

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.propagator import AliasPropagator
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "logo.pdf"
        output = Path(directory) / "redacted.pdf"
        with pymupdf.open() as logo:
            page = logo.new_page(width=300, height=60)
            page.insert_text((10, 42), "Perkins&Will", fontsize=30)
            image = page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
        target = pymupdf.Rect(72, 100, 300, 146)
        untouched = pymupdf.Rect(72, 250, 300, 296)
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_image(target, stream=image)
            page.insert_image(untouched, stream=image)
            reference_pixels = page.get_pixmap(clip=untouched).samples
            pdf.save(source)
        document = _document("Perkins &Will")
        for index, span in enumerate(document.spans):
            span.bbox = [target.x0 + index * 100, target.y0, target.x0 + (index + 1) * 100, target.y1]
            span.is_ocr = True
        findings = AliasPropagator().propagate(document, {"entities": [{
            "canonical": "Perkins&Will", "entity_type": "architect_firm_name", "aliases": [],
        }]})
        assert findings
        cluster = EntityCluster(
            cluster_id="logo", canonical_text="Perkins&Will", variants=["Perkins&Will"],
            entity_type=EntityType.ARCHITECT_FIRM_NAME, total_occurrences=1, pages=[1],
            proposed_action=ActionType.PSEUDONYMIZE, confidence=0.99,
            spans=document.spans, occurrences=[document.spans],
        )
        result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), [cluster], [{
            "cluster_id": "logo", "action": "pseudonymize", "pseudonym": "ORG_1",
        }])
        assert result["success"], result
        with pymupdf.open(output) as pdf:
            page = pdf[0]
            assert page.get_pixmap(clip=untouched).samples == reference_pixels
            dark_pixels = 0
            for item in page.get_images(full=True):
                if any(rect.intersects(target) for rect in page.get_image_rects(item[0])):
                    dark_pixels += sum(value < 64 for value in pymupdf.Pixmap(pdf, item[0]).samples)
            assert dark_pixels == 0
        with patch.object(
            pymupdf.Page, "get_textpage_ocr",
            lambda page, **kwargs: page.get_textpage(),
        ):
            assert Verifier().verify_occurrences(str(output), [cluster], [{
                "cluster_id": "logo", "action": "pseudonymize",
            }]) == []


def test_scanned_form_rules_are_not_returned_as_short_ocr_words() -> None:
    import pymupdf
    from unittest.mock import patch

    from spec_redaction.ingestion.extractor import _ocr_page_words

    recognized = [(0.1, 0.1 + index * 0.03, 0.2, 0.12 + index * 0.03, text, 0, index, 0)
                  for index, text in enumerate((
                      "Project", "Contractor", "Material", "Suppliers", "Number", "Phone", "Address", "Section",
                  ))]
    recognized.extend([
        (0.1, 0.4, 0.95, 0.403, "Cee", 1, 0, 0),
        (0.1, 0.5, 0.15, 0.52, "Cee", 2, 0, 0),
        (0.1, 0.6, 0.95, 0.62, "contact@exampleconstruction.com", 3, 0, 0),
    ])
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=800, height=600)
        with patch("spec_redaction.ingestion.extractor._ocr_image_words", return_value=recognized):
            words = _ocr_page_words(page)
    assert len(words) == len(recognized) - 1
    assert sum(word[4] == "Cee" for word in words) == 1
    assert next(word for word in words if word[4] == "Cee")[2] < 200
    assert any(word[4] == "contact@exampleconstruction.com" for word in words)


def test_sideways_scanned_forms_recover_text_in_original_page_coordinates() -> None:
    import pymupdf
    from unittest import SkipTest

    try:
        pymupdf.get_tessdata()
    except Exception:
        raise SkipTest("Tesseract OCR is not installed or tessdata is not available")

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        source = Path(directory) / "sideways-forms.pdf"
        with pymupdf.open() as artwork, pymupdf.open() as pdf:
            form = artwork.new_page(width=700, height=500)
            lines = [
                "SUBCONTRACTORS AND MAJOR MATERIAL SUPPLIERS LIST",
                "Project: Example Building", "From Contractor: Example Construction",
                "Project Number: 12345", "Phone Number: 555 123 4567",
                "Street Address: 123 Example Avenue", "City: Example City",
                "Attach supplemental sheets if necessary", "Section Number and Title",
            ]
            for index, text in enumerate(lines):
                form.insert_text((40, 50 + index * 45), text, fontsize=14)
            original_word = next(word for word in form.get_text("words") if word[4] == "SUPPLIERS")
            expected = []
            for rotation in (0, 90, 180, 270):
                matrix = pymupdf.Matrix(1, 1).prerotate(rotation)
                bounds = form.rect * matrix
                rectangle = pymupdf.Rect(original_word[:4]) * matrix
                rectangle += (-bounds.x0, -bounds.y0, -bounds.x0, -bounds.y0)
                expected.append(rectangle)
                page = pdf.new_page(width=bounds.width, height=bounds.height)
                page.insert_image(page.rect, stream=form.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2).prerotate(rotation), alpha=False,
                ).tobytes("png"))
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        targets = []
        for number, rectangle in enumerate(expected, 1):
            words = [span for span in document.spans if span.page_number == number]
            matches = [span for span in words if span.text.upper() == "SUPPLIERS"]
            assert len(matches) == 1, (number, [span.text for span in words])
            targets.append(matches[0])
            recovered = pymupdf.Rect(matches[0].bbox)
            assert (recovered & rectangle).get_area() / recovered.get_area() > 0.6, (number, recovered, rectangle)
            assert all(span.is_ocr for span in words)
            assert all(pymupdf.Rect(0, 0, 700 if number % 2 else 500, 500 if number % 2 else 700)
                       .contains(pymupdf.Rect(span.bbox)) for span in words)
        cluster = EntityCluster(
            cluster_id="sideways-word", canonical_text="SUPPLIERS", variants=["SUPPLIERS"],
            entity_type=EntityType.ARCHITECT_FIRM_NAME, total_occurrences=4, pages=[1, 2, 3, 4],
            proposed_action=ActionType.REMOVE, confidence=1.0, spans=targets,
            occurrences=[[span] for span in targets],
        )
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"}]
        retained = Verifier().verify_occurrences(str(source), [cluster], decisions)
        assert len(retained) == 4, retained
        output = Path(directory) / "removed.pdf"
        assert Redactor().redact_document(str(source), str(output), [cluster], decisions)["success"]
        assert Verifier().verify_occurrences(str(output), [cluster], decisions) == []
        with pymupdf.open(source) as original, pymupdf.open(output) as removed:
            for index in range(4):
                for span in document.spans:
                    if span.page_number == index + 1 and span.text.upper() == "PHONE":
                        clip = pymupdf.Rect(span.bbox)
                        assert original[index].get_pixmap(clip=clip).samples == removed[index].get_pixmap(clip=clip).samples


def test_actual_permit_sideways_form_preserves_labels_after_targeted_removal() -> None:
    import hashlib
    import pymupdf
    from types import SimpleNamespace
    from unittest import SkipTest
    from unittest.mock import Mock

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.verify.verifier import Verifier

    specification = ROOT / "data/input/permit pdf part 1.pdf"
    if not specification.exists():
        raise SkipTest("Optional permit PDF is not present")
    original_hash = hashlib.sha256(specification.read_bytes()).hexdigest()
    with TemporaryDirectory() as directory:
        source = Path(directory) / "sideways-permit.pdf"
        output = Path(directory) / "removed.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=16, to_page=16)
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        words = {span.text.casefold().strip(":,."): span for span in document.spans}
        assert {"subcontractors", "suppliers", "phone", "project", "alexandria"} <= set(words), set(words)
        target = words["alexandria"]
        cluster = EntityCluster(
            cluster_id="sideways-address", canonical_text=target.text, variants=[target.text],
            entity_type=EntityType.SITE_ADDRESS, total_occurrences=1, pages=[1],
            proposed_action=ActionType.REMOVE, confidence=1.0, spans=[target], occurrences=[[target]],
        )
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock())
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        with pymupdf.open(source) as pdf:
            candidates = detector._page_candidates(pdf[0], document)
            logo_area = pymupdf.Rect(70, 600, 115, 705)
            anchors = [candidate for candidate in candidates
                       if detector._page_rect(pdf[0], candidate["bbox"]).intersects(logo_area)]
            assert len(anchors) == 2, anchors
            assert all(detector._page_rect(pdf[0], candidate["bbox"]).width < 45 for candidate in anchors)
        client.call_with_retries.return_value = {
            "review_complete": True, "unresolved": [], "regions": [{
                "kind": "logo", "confidence": "high", "bbox": [0, 0, 1, 1],
                "anchor_ids": [candidate["anchor_id"] for candidate in anchors],
            }],
        }
        visual = detector.detect(str(source), document)
        assert visual["success"], visual
        graphic = visual["findings"][0].spans[0]
        assert pymupdf.Rect(graphic.image_bbox).width < 45
        assert pymupdf.Rect(graphic.image_bbox).height < 110
        logo_cluster = EntityCluster(
            cluster_id="sideways-logo", canonical_text=graphic.text,
            entity_type=EntityType.NAMED_SUPPLIER, total_occurrences=1, pages=[1],
            proposed_action=ActionType.REMOVE, confidence=1.0, spans=[graphic], occurrences=[[graphic]],
        )
        clusters = [cluster, logo_cluster]
        decisions = [{"cluster_id": item.cluster_id, "action": "remove"} for item in clusters]
        assert Verifier().verify_occurrences(str(source), clusters, decisions)
        assert Redactor().redact_document(str(source), str(output), clusters, decisions)["success"]
        assert Verifier().verify_occurrences(str(output), clusters, decisions, original_pdf=str(source)) == []
        with pymupdf.open(source) as original, pymupdf.open(output) as removed:
            assert original[0].rotation == removed[0].rotation == 0
            for label in ("phone", "project", "suppliers", "subcontractors"):
                clip = pymupdf.Rect(words[label].bbox)
                assert original[0].get_pixmap(clip=clip).samples == removed[0].get_pixmap(clip=clip).samples
    assert hashlib.sha256(specification.read_bytes()).hexdigest() == original_hash


def test_stencil_logo_pixels_are_verified_without_dropping_null_colorspace_alpha() -> None:
    import pymupdf

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "stencil.pdf"
        output = Path(directory) / "removed.pdf"
        target = pymupdf.Rect(100, 120, 160, 180)
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((100, 240), "Preserve this technical label")
            xref = page.insert_image(target, pixmap=pymupdf.Pixmap(
                pymupdf.csGRAY, 8, 8, bytes([0] * 64), False,
            ))
            pdf.xref_set_key(xref, "ImageMask", "true")
            pdf.xref_set_key(xref, "ColorSpace", "null")
            pdf.xref_set_key(xref, "BitsPerComponent", "1")
            pdf.xref_set_key(xref, "Decode", "[1 0]")
            pdf.update_stream(xref, bytes([255] * 8))
            pdf.save(source)
        span = Span(text="[stencil_logo]", start_char=0, end_char=14, page_number=1,
                    bbox=list(target), image_bbox=list(target), is_ocr=True, block_number=8,
                    image_kind="identity_graphic", image_word_count=1)
        cluster = EntityCluster(
            cluster_id="stencil", canonical_text=span.text, variants=[span.text],
            entity_type=EntityType.ARCHITECT_FIRM_NAME, total_occurrences=1, pages=[1],
            proposed_action=ActionType.REMOVE, confidence=1.0, spans=[span], occurrences=[[span]],
        )
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"}]
        with pymupdf.open(source) as pdf:
            assert pymupdf.Pixmap(pdf, xref).colorspace is None
        retained = Verifier().verify_occurrences(str(source), [cluster], decisions)
        assert any("logo image pixels remain" in issue for issue in retained), retained
        assert Redactor().redact_document(str(source), str(output), [cluster], decisions)["success"]
        assert Verifier().verify_occurrences(str(output), [cluster], decisions) == []
        with pymupdf.open(output) as pdf:
            assert "Preserve this technical label" in pdf[0].get_text()


def test_later_page_logo_discovery_removes_repeated_assets_and_preserves_forms() -> None:
    import pymupdf
    from unittest.mock import patch

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.propagator import AliasPropagator
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.pseudonymize.mapper import Pseudonymizer

    def image_asset(text, symbol=False):
        with pymupdf.open() as asset:
            page = asset.new_page(width=360, height=80)
            page.insert_text((36, 50), text, fontsize=24)
            if symbol:
                page.draw_rect(pymupdf.Rect(6, 30, 24, 48), color=(1, 0, 0), fill=(1, 0, 0))
            words = [tuple(value / (360 if index % 2 == 0 else 80)
                           for index, value in enumerate(word[:4])) + tuple(word[4:])
                     for word in page.get_text("words")]
            return page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"), words

    logo, logo_words = image_asset("Gensler", symbol=True)
    heading, heading_words = image_asset("Request for Interpretation")
    target = pymupdf.Rect(360, 24, 594, 76)
    unrelated = pymupdf.Rect(36, 100, 270, 152)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "later-logos.pdf"
        with pymupdf.open() as pdf:
            for index in range(5):
                page = pdf.new_page()
                page.insert_text((72, 200), "RFI Number: RFI-7291")
                page.insert_text((72, 230), "E-Mail Address: contact@example.com")
                if index >= 3:
                    page.insert_image(target, stream=logo)
                    page.insert_image(unrelated, stream=heading)
            reference_pixels = pdf[3].get_pixmap(clip=unrelated).samples
            pdf.save(source)
        with patch(
            "spec_redaction.ingestion.extractor._ocr_image_words",
            side_effect=[logo_words, heading_words], create=True,
        ) as ocr:
            document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        logos = [span for span in document.spans if span.text == "Gensler" and span.is_ocr]
        assert len(logos) == 2, logos
        assert ocr.call_count == 2
        assert {span.page_number for span in logos} == {4, 5}
        assert all(span.image_bbox == list(target) and span.image_word_count == 1 for span in logos)
        assert all(target.contains(pymupdf.Rect(span.bbox)) for span in logos)
        findings = AliasPropagator().propagate(document, {"entities": [{
            "canonical": "Gensler", "entity_type": "architect_firm_name", "aliases": [],
        }]})
        assert {span.page_number for finding in findings for span in finding.spans} == {4, 5}
        cluster = EntityCluster(
            cluster_id="raster-logo", canonical_text="Gensler", variants=["Gensler"],
            entity_type=EntityType.ARCHITECT_FIRM_NAME, total_occurrences=2, pages=[4, 5],
            proposed_action=ActionType.PSEUDONYMIZE, confidence=0.99, spans=logos,
            occurrences=[[span] for span in logos],
        )
        from spec_redaction.verify.verifier import Verifier

        with patch.object(pymupdf.Page, "get_textpage_ocr", lambda page, **kwargs: page.get_textpage()):
            retained = Verifier().verify_occurrences(str(source), [cluster], [{
                "cluster_id": cluster.cluster_id, "action": "pseudonymize", "pseudonym": "ORG_1",
            }])
        assert len(retained) == 2 and all("logo image pixels" in issue for issue in retained), retained
        for action in ("pseudonymize", "remove"):
            output = Path(directory) / f"{action}.pdf"
            result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), [cluster], [{
                "cluster_id": cluster.cluster_id, "action": action, "pseudonym": "ORG_1",
            }])
            assert result["success"], result
            with pymupdf.open(output) as pdf:
                for page_index in (3, 4):
                    page = pdf[page_index]
                    assert "RFI Number: RFI-7291" in page.get_text()
                    assert "E-Mail Address: contact@example.com" in page.get_text()
                    assert page.get_pixmap(clip=unrelated).samples == reference_pixels
                    for image in page.get_images(full=True):
                        if any(rect.intersects(target) for rect in page.get_image_rects(image[0])):
                            assert all(value >= 250 for value in pymupdf.Pixmap(pdf, image[0]).samples)
            with patch.object(pymupdf.Page, "get_textpage_ocr", lambda page, **kwargs: page.get_textpage()):
                assert Verifier().verify_occurrences(str(output), [cluster], [{
                    "cluster_id": cluster.cluster_id, "action": action, "pseudonym": "ORG_1",
                }]) == []


def test_professional_register_detects_people_and_complete_seal_images() -> None:
    import pymupdf
    from unittest import SkipTest

    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    specification = ROOT / "data/input/Specs.pdf"
    if not specification.exists():
        raise SkipTest("Optional real professional seals PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "seals-page.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=0, to_page=0)
            expected_images = [image["bbox"] for image in pdf[0].get_image_info(xrefs=True)]
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        findings = RuleDetector(str(ROOT / "configs/rules.yaml")).detect(document)
        for name in ("Neil Sheehan", "Nicholas Torres"):
            people = [finding for finding in findings if finding.entity_text == name]
            assert people, name
            assert all(finding.entity_type in {EntityType.ARCHITECT_OF_RECORD_NAME, EntityType.REGISTRANT_NAME}
                       for finding in people)
        assert not any(finding.entity_type in {EntityType.ARCHITECT_OF_RECORD_NAME, EntityType.REGISTRANT_NAME}
                       and ("Woolpert" in finding.entity_text or "Chavez" in finding.entity_text)
                       for finding in findings)
        assert {finding.entity_text for finding in findings if finding.evidence.get("license_number")} == {"65334", "63713"}
        stamps = [finding for finding in findings if finding.entity_type == EntityType.PROFESSIONAL_SEAL
                  and finding.evidence.get("complete_image")]
        assert len(stamps) == 2, [(finding.entity_type, finding.entity_text) for finding in findings]
        assert {tuple(span.bbox) for finding in stamps for span in finding.spans} == set(expected_images)
        assert all(finding.learned_action == ActionType.REMOVE for finding in stamps)


def test_professional_register_propagates_names_and_respects_record_boundaries() -> None:
    detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
    firm_document = _document("KL&A Engineers & Builders\nStructural Engineer\n[professional_seal]")
    firm_document.spans[-1].image_kind = "professional_seal"
    firms = [finding for finding in detector._detect_professional_register(firm_document)
             if finding.entity_type == EntityType.ENGINEER_FIRM_NAME]
    assert len(firms) == 1 and firms[0].entity_text == "KL&A Engineers & Builders"
    assert firms[0].evidence["route"] == "verify" and not firms[0].rule_auto_eligible
    assert all("Structural" not in span.text for span in firms[0].spans)
    firm_document.spans[-1].image_kind = None
    assert not detector._detect_professional_register(firm_document)
    generic = _document("Trade Contractor\nStructural Engineer\n[professional_seal]")
    generic.spans[-1].image_kind = "professional_seal"
    assert not any(finding.entity_type == EntityType.ENGINEER_FIRM_NAME
                   for finding in detector._detect_professional_register(generic))
    document = _document(
        "DESIGN PROFESSIONALS OF RECORD\nArchitect:\n"
        "1. Atlas Consulting Engineers\n2. Oliver Hayes\n3. License No.54321\n"
        "Oliver Hayes approves the drawings.\n"
        "Structural Engineer:\n2. Mechanical Coordinator\n3. License No.87654\n"
        "Architect:\n2. Martin Bell\n3. License No.76543\n"
    )
    for span in document.spans:
        span.bbox = [72 + span.word_number * 48, span.block_number * 18,
                     116 + span.word_number * 48, span.block_number * 18 + 10]
        if span.block_number == 11:
            span.page_number = 2
    document.page_count = 2
    findings = RuleDetector(str(ROOT / "configs/rules.yaml")).detect(document)
    people = [finding for finding in findings
              if finding.entity_type in {EntityType.ARCHITECT_OF_RECORD_NAME, EntityType.REGISTRANT_NAME}]
    assert {finding.entity_text for finding in people} == {"Oliver Hayes"}, [(finding.entity_text, finding.spans) for finding in people]
    locations = {span.start_char for finding in people for span in finding.spans}
    expected = {span.start_char for span in document.spans if span.text in {"Oliver", "Hayes"}}
    assert locations == expected
    assert all(finding.evidence.get("licensed_professional") for finding in people)


def test_professional_seal_bounds_preserve_adjacent_native_text() -> None:
    import io
    import pymupdf
    from PIL import Image, ImageDraw
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "seal-border.pdf"
        output = Path(directory) / "redacted.pdf"
        image = Image.new("RGB", (200, 200), "white")
        ImageDraw.Draw(image).ellipse((10, 10, 190, 190), outline="black", width=3)
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=500)
            page.insert_text((72, 80), "SEALS PAGE")
            page.insert_text((72, 110), "Structural Engineer:")
            page.insert_text((72, 140), "License No. 12345")
            page.insert_text((72, 166), "design professionals of record.", fontsize=7.2)
            design = next(word for word in page.get_text("words") if word[4] == "design")
            page.insert_image(pymupdf.Rect(72, design[3] - 0.21, 172, design[3] + 99.79),
                              stream=encoded.getvalue())
            before = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=pymupdf.Rect(design[:4])).samples
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        seals = [span for span in document.spans if span.image_kind == "professional_seal"]
        assert seals
        detector = VisualIdentityDetector(None, directory, cache_enabled=False)
        with pymupdf.open(source) as pdf:
            for span in seals:
                detector._check_page_bounds(pdf[0], [{"kind": "professional_seal", "confidence": "high",
                    "bbox": detector._normalized(pdf[0], pymupdf.Rect(span.image_bbox)),
                    "anchor_ids": ["anchor_1"]}], document)
            native_word = next(span for span in document.spans if span.text == "design")
            original_bounds = list(native_word.bbox)
            for unsafe_bounds in ([*original_bounds[:3], original_bounds[3] + 0.05],
                                  [original_bounds[0], original_bounds[3] - 6, *original_bounds[2:]]):
                native_word.bbox = unsafe_bounds
                try:
                    detector._check_page_bounds(pdf[0], [{"kind": "professional_seal", "confidence": "high",
                        "bbox": detector._normalized(pdf[0], pymupdf.Rect(seals[0].image_bbox)),
                        "anchor_ids": ["anchor_1"]}], document)
                except ValueError as error:
                    assert "cuts source word 'design'" in str(error)
                else:
                    raise AssertionError("Confirmed assets cannot exceed the edge-contact limits")
                finally:
                    native_word.bbox = original_bounds
            for clipped in (pymupdf.Rect(design[0], (design[1] + design[3]) / 2, design[2], design[3] + 100),
                            pymupdf.Rect(seals[0].image_bbox) + (0, -0.1, 0, 0)):
                try:
                    detector._check_page_bounds(pdf[0], [{"kind": "professional_seal", "confidence": "high",
                        "bbox": detector._normalized(pdf[0], clipped), "anchor_ids": ["anchor_1"]}], document)
                except ValueError as error:
                    assert "cuts source word 'design'" in str(error)
                else:
                    raise AssertionError("A source ID cannot authorize a shifted or visibly clipping box")
        clusters = [EntityCluster(cluster_id=f"seal_{index}", canonical_text=span.text,
            entity_type=EntityType.PROFESSIONAL_SEAL, confidence=1.0, proposed_action=ActionType.REMOVE,
            spans=[span], occurrences=[[span]], total_occurrences=1, pages=[1])
            for index, span in enumerate(seals)]
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in clusters]
        assert Redactor().redact_document(str(source), str(output), clusters, decisions)["success"]
        assert not Verifier().verify_graphic_regions(str(output), seals, clusters, decisions)
        with pymupdf.open(output) as pdf:
            assert "design professionals of record." in pdf[0].get_text()
            after = pdf[0].get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=pymupdf.Rect(design[:4])).samples
            assert all(actual == expected for expected, actual in zip(before, after) if expected != 255)


def test_known_professional_seals_do_not_require_readable_stamp_ocr() -> None:
    import pymupdf
    from unittest import SkipTest
    from unittest.mock import patch

    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    specification = ROOT / "data/input/Specs.pdf"
    if not specification.exists():
        raise SkipTest("Optional real professional seals PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "seals-page.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=0, to_page=0)
            pdf.save(source)
        for enabled in (False, True):
            with patch("spec_redaction.ingestion.extractor._ocr_image_words",
                       side_effect=AssertionError("Known license-backed seals must not rely on stamp OCR")):
                document = extract_text_with_coordinates(str(source), ocr_identity_images=enabled)
            assert len([span for span in document.spans if span.image_kind == "professional_seal"]) == 2
            assert not any(span.is_ocr and span.image_kind is None for span in document.spans)


def test_actual_professional_seals_black_out_completely_and_preserve_adjacent_text() -> None:
    from collections import Counter
    import pymupdf
    from unittest import SkipTest

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.verify.verifier import Verifier

    specification = ROOT / "data/input/Specs.pdf"
    if not specification.exists():
        raise SkipTest("Optional real professional seals PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "seals-page.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=0, to_page=0)
            original_words = Counter(word[4] for word in pdf[0].get_text("words"))
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        detector = VisualIdentityDetector(None, directory, cache_enabled=False)
        with pymupdf.open(source) as pdf:
            seals = [span for span in document.spans if span.image_kind == "professional_seal"]
            regions = [{"kind": "professional_seal", "confidence": "high", "anchor_ids": ["anchor_1"],
                        "bbox": detector._normalized(pdf[0], pymupdf.Rect(span.image_bbox))} for span in seals]
            detector._check_page_bounds(pdf[0], regions, document)
        findings = RuleDetector(str(ROOT / "configs/rules.yaml")).detect(document)
        targets = [finding for finding in findings
                   if finding.entity_text in {"Neil Sheehan", "Nicholas Torres"}
                   or finding.evidence.get("complete_image") or finding.evidence.get("license_number")]
        clusters = [EntityCluster(
            cluster_id=f"professional_{index}", canonical_text=finding.entity_text,
            entity_type=EntityType(finding.entity_type), confidence=1.0,
            proposed_action=ActionType.REMOVE, spans=finding.spans,
            occurrences=finding.occurrences, total_occurrences=1, pages=[1], variants=[finding.entity_text],
        ) for index, finding in enumerate(targets)]
        expected = original_words.copy()
        for finding in targets:
            for span in finding.spans:
                if span.image_kind is None:
                    expected.pop(span.text, None)
        stamps = [cluster for cluster in clusters if any(span.image_kind == "professional_seal" for span in cluster.spans)]
        retained = Verifier().verify_occurrences(str(source), stamps, [{
            "cluster_id": cluster.cluster_id, "action": "remove",
        } for cluster in stamps])
        assert len(retained) == 2 and all("seal image pixels" in issue for issue in retained), retained
        for style in ("normal", "blackout"):
            output = Path(directory) / f"{style}.pdf"
            decisions = [{"cluster_id": cluster.cluster_id,
                          "action": "pseudonymize" if style == "normal" and cluster in stamps else "remove",
                          "pseudonym": "ORG_999"} for cluster in clusters]
            result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), clusters, decisions)
            assert result["success"], result
            assert result["coverage"]["complete"]
            assert Verifier().verify_occurrences(str(output), clusters, decisions) == []
            with pymupdf.open(output) as pdf:
                page = pdf[0]
                actual = Counter(word[4] for word in page.get_text("words"))
                assert actual == expected, (expected - actual, actual - expected)
                for cluster in clusters:
                    for span in cluster.spans:
                        if span.image_kind != "professional_seal":
                            continue
                        rect = pymupdf.Rect(span.image_bbox)
                        interior = pymupdf.Rect(rect.x0 + 1, rect.y0 + 1, rect.x1 - 1, rect.y1 - 1)
                        assert all(value <= 5 for value in page.get_pixmap(clip=interior).samples)
                        for image in page.get_image_info(xrefs=True):
                            if pymupdf.Rect(image["bbox"]).intersects(rect):
                                assert all(value >= 250 for value in pymupdf.Pixmap(pdf, image["xref"]).samples)


def test_actual_cwc_seal_without_native_license_is_a_complete_region() -> None:
    import pymupdf
    from unittest import SkipTest
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    specification = ROOT / "data/input/CWC-JOC_100PerCD_ProjMan_2024-09-06_DigitallySigned_part1.pdf"
    if not specification.exists():
        raise SkipTest("Optional CWC professional seals PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "civil-seal.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=4, to_page=4)
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=False)
        seals = [span for span in document.spans if span.image_kind == "professional_seal"]
        assert seals, "The civil engineer seal has no native license label but must be fully removed"
        assert any(span.bbox[0] < 370 and span.bbox[2] > 531 for span in seals)
        findings = RuleDetector().detect(document)
        assert any(finding.entity_type == EntityType.PROFESSIONAL_SEAL for finding in findings)


def test_actual_cwc_tiled_scanline_and_outlined_seal_pages_are_extracted_together() -> None:
    import pymupdf
    from unittest import SkipTest
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    specification = ROOT / "data/input/CWC-JOC_100PerCD_ProjMan_2024-09-06_DigitallySigned_part1.pdf"
    if not specification.exists():
        raise SkipTest("Optional CWC professional seals PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "composite-seals.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            for number in (4, 6, 8, 12):
                pdf.insert_pdf(original, from_page=number, to_page=number)
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        seals = [span for span in document.spans if span.image_kind == "professional_seal"]
        assert {span.page_number for span in seals} == {1, 2, 3, 4}
        assert len(seals) == 4, "Each composite seal must be represented once, not as individual tiles/scanlines"
        assert all(span.bbox[0] < 370 and span.bbox[2] > 531 for span in seals)
        assert all(any(span.page_number == page and span.text == "Division" for span in document.spans)
                   for page in (1, 2, 3, 4))
        from spec_redaction.apply.redactor import Redactor
        from spec_redaction.verify.verifier import Verifier

        clusters = [EntityCluster(cluster_id=f"seal_{index}", canonical_text="Professional seal",
                    entity_type=EntityType.PROFESSIONAL_SEAL, confidence=1.0, proposed_action=ActionType.REMOVE,
                    spans=[span], occurrences=[[span]], total_occurrences=1, pages=[span.page_number])
                    for index, span in enumerate(seals)]
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in clusters]
        output = Path(directory) / "removed.pdf"
        assert Redactor().redact_document(str(source), str(output), clusters, decisions)["success"]
        assert Verifier().verify_occurrences(str(output), clusters, decisions) == []
        with pymupdf.open(source) as original, pymupdf.open(output) as redacted:
            for index in range(4):
                clip = pymupdf.Rect(65, 340, 350, 520)
                assert original[index].get_pixmap(clip=clip).samples == redacted[index].get_pixmap(clip=clip).samples


def test_visual_identity_handles_cropped_rotated_pages_without_moving_targets() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "rotated.pdf"
        output = Path(directory) / "removed.pdf"
        with pymupdf.open() as pdf:
            for rotation in (0, 90, 180, 270):
                page = pdf.new_page(width=600, height=800)
                page.insert_text((70, 100), "Ordinary technical requirements")
                page.draw_circle((450, 650), 25, color=(0, 0, 1))
                page.set_cropbox(pymupdf.Rect(50, 60, 550, 760))
                page.set_rotation(rotation)
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        response = {"review_complete": True, "unresolved": [], "regions": [
            {"kind": "logo", "confidence": "high", "bbox": [730, 790, 870, 890]}]}
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock(return_value=response))
        result = VisualIdentityDetector(client, directory).detect(str(source), document)
        assert result["success"] and len(result["findings"]) == 4
        clusters = [EntityCluster(cluster_id=f"graphic_{index}", canonical_text=finding.entity_text,
                    entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0, proposed_action=ActionType.REMOVE,
                    spans=finding.spans, occurrences=finding.occurrences, total_occurrences=1, pages=[index + 1])
                    for index, finding in enumerate(result["findings"])]
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in clusters]
        assert Redactor().redact_document(str(source), str(output), clusters, decisions)["success"]
        spans = [span for cluster in clusters for span in cluster.spans]
        assert Verifier().verify_graphic_regions(str(output), spans) == []
        assert Verifier().verify_graphic_regions(str(source), spans)
        with pymupdf.open(source) as original, pymupdf.open(output) as redacted:
            assert [page.rotation for page in original] == [0, 90, 180, 270]
            assert [page.rotation for page in redacted] == [0, 90, 180, 270]
            assert all(page.get_text().strip() == "Ordinary technical requirements" for page in redacted)


def test_graphic_blackouts_use_exact_bounds_in_every_redacting_mode() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.verify.verifier import Verifier

    targets = [
        ("logo", pymupdf.Rect(100, 100, 180, 140)),
        ("professional_seal", pymupdf.Rect(220, 100, 300, 180)),
        ("signature", pymupdf.Rect(100, 230, 180, 250)),
        ("digital_signature", pymupdf.Rect(220, 230, 300, 260)),
    ]
    wordmark = pymupdf.Rect(100, 360, 260, 400)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "graphics.pdf"
        with pymupdf.open() as asset:
            page = asset.new_page(width=320, height=80)
            page.insert_text((30, 55), "Acme Architects", fontsize=30)
            page.draw_rect(pymupdf.Rect(5, 25, 20, 55), color=None, fill=(0, 0, 1))
            image = page.get_pixmap().tobytes("png")
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=500)
            page.insert_text((40, 455), "Ordinary technical requirements")
            for _, rect in targets:
                page.draw_rect(rect + (3, 3, -3, -3), color=None, fill=(0, 0, 1))
            page.insert_image(wordmark, stream=image)
            for rect in [rect for _, rect in targets] + [wordmark]:
                page.draw_line((rect.x1 + 1, rect.y0 + 3), (rect.x1 + 1, rect.y1 - 3),
                               color=(0, 0.6, 0), width=0.4)
            pdf.save(source)
        response = {"review_complete": True, "unresolved": [], "regions": [
            {"kind": kind, "confidence": "high", "bbox": [
                coordinate * 1000 / (400 if index % 2 == 0 else 500)
                for index, coordinate in enumerate(rect)]}
            for kind, rect in targets
        ]}
        client = SimpleNamespace(deployment_name="offline", api_version="test",
                                 call_with_retries=Mock(return_value=response))
        result = VisualIdentityDetector(client, directory).detect(str(source), _document("Ordinary text"))
        assert result["success"] and len(result["findings"]) == len(targets)
        spans = [finding.spans[0] for finding in result["findings"]]
        assert [span.image_bbox for span in spans] == [list(rect) for _, rect in targets]
        spans.append(Span(text="Acme Architects", start_char=1000, end_char=1015,
                          page_number=1, block_number=100, bbox=[115, 370, 250, 390],
                          is_ocr=True, image_bbox=list(wordmark), image_word_count=1))
        clusters = [EntityCluster(cluster_id=f"graphic_{index}", canonical_text=span.text,
                    entity_type=EntityType.PROFESSIONAL_SEAL if span.image_kind == "professional_seal"
                    else EntityType.ARCHITECT_FIRM_NAME, confidence=1.0, proposed_action=ActionType.REMOVE,
                    spans=[span], occurrences=[[span]], total_occurrences=1, pages=[1])
                    for index, span in enumerate(spans)]
        for action in ("remove", "pseudonymize", "generalize"):
            output = Path(directory) / f"{action}.pdf"
            decisions = [{"cluster_id": cluster.cluster_id, "action": action,
                          "pseudonym": "ORG_REPLACEMENT"} for cluster in clusters]
            applied = Redactor().redact_document(str(source), str(output), clusters, decisions)
            assert applied["success"], applied
            assert not Verifier().verify_graphic_regions(str(output), spans[:-1])
            with pymupdf.open(source) as original, pymupdf.open(output) as redacted:
                assert redacted[0].get_text().strip() == "Ordinary technical requirements"
                for span in spans:
                    rect = pymupdf.Rect(span.image_bbox)
                    assert max(redacted[0].get_pixmap(clip=rect + (0.5, 0.5, -0.5, -0.5)).samples) == 0
                    outside = [pymupdf.Rect(rect.x0 - 2, rect.y0 - 2, rect.x0, rect.y1 + 2),
                               pymupdf.Rect(rect.x1, rect.y0 - 2, rect.x1 + 2, rect.y1 + 2),
                               pymupdf.Rect(rect.x0, rect.y0 - 2, rect.x1, rect.y0),
                               pymupdf.Rect(rect.x0, rect.y1, rect.x1, rect.y1 + 2)]
                    for clip in outside:
                        assert (original[0].get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip).samples
                                == redacted[0].get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=clip).samples), (action, span.text, clip)


def test_visual_identity_repairs_bounds_that_cut_technical_words() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "overshoot.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.insert_text((40, 230), "Concrete shall meet ASTM C 150.", fontsize=12)
            page.draw_circle((300, 130), 40, color=(0, 0, 1))
            pdf.save(source)
        responses = [{"review_complete": True, "unresolved": [], "regions": [
            {"kind": "professional_seal", "confidence": "high", "bbox": bounds}]}
            for bounds in ([450, 180, 900, 650], [625, 200, 875, 450])]
        client = SimpleNamespace(deployment_name="offline", api_version="test",
                                 call_with_retries=Mock(side_effect=responses))
        result = VisualIdentityDetector(client, directory).detect(
            str(source), extract_text_with_coordinates(str(source)))
        assert result["success"], result
        assert result["findings"][0].spans[0].image_bbox == [250, 80, 350, 180]
        assert client.call_with_retries.call_count == 2
        assert "correct" in client.call_with_retries.call_args.args[0].lower()


def test_visual_identity_uses_source_bounds_for_selected_graphics() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector, VISUAL_SCHEMA
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    region_schema = VISUAL_SCHEMA["properties"]["regions"]["items"]
    assert set(region_schema["required"]) == set(region_schema["properties"])
    assert region_schema["properties"]["anchor_ids"]["type"] == "array"
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source_bounds.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.insert_text((40, 230), "Concrete shall meet ASTM C 150.")
            page.draw_circle((300, 130), 40, color=(0, 0, 1))
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        document.spans.append(Span(text="[professional_seal]", start_char=1000, end_char=1019,
            page_number=1, block_number=100, bbox=[259, 89, 341, 171], is_ocr=True,
            image_bbox=[259, 89, 341, 171], image_kind="professional_seal", image_word_count=1))
        document.spans.append(Span(text="garbled_ocr", start_char=1020, end_char=1031,
            page_number=1, block_number=101, bbox=[250, 85, 350, 112], is_ocr=True))
        response = {"review_complete": True, "unresolved": [], "regions": [{
            "kind": "professional_seal", "confidence": "high", "anchor_ids": ["anchor_1"],
            "bbox": [450, 180, 900, 650]}]}
        client = SimpleNamespace(deployment_name="offline", api_version="test",
                                 call_with_retries=Mock(return_value=response))
        detector = VisualIdentityDetector(client, directory)
        result = detector.detect(str(source), document)
        assert result["success"], result
        assert result["findings"][0].spans[0].image_bbox == [259, 89, 341, 171]
        assert "confirmed_professional_seal" in client.call_with_retries.call_args.args[0]
        assert "source_text" in client.call_with_retries.call_args.args[0]
        assert detector.detect(str(source), document)["success"]
        assert client.call_with_retries.call_count == 1


def test_graphic_blackout_supersedes_contained_text_replacements() -> None:
    import pymupdf
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "overlapping.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.draw_circle((200, 150), 40, color=(0, 0, 1))
            page.insert_text((120, 118), "Acme")
            page.insert_text((295, 118), "Beta")
            words = page.get_text("words")
            pdf.save(source)
        graphic = Span(text="[professional_seal]", start_char=1000, end_char=1019,
            page_number=1, block_number=100, bbox=[100, 100, 300, 200], is_ocr=True,
            image_bbox=[100, 100, 300, 200], image_kind="professional_seal", image_word_count=1)
        text = Span(text="Acme", start_char=0, end_char=4, page_number=1, bbox=list(words[0][:4]))
        crossing = Span(text="Beta", start_char=5, end_char=9, page_number=1, block_number=1, bbox=list(words[1][:4]))
        clusters = [EntityCluster(cluster_id=f"contained_{index}", canonical_text=span.text,
            entity_type=EntityType.ARCHITECT_FIRM_NAME, confidence=1.0, proposed_action=ActionType.REMOVE,
            spans=[span], occurrences=[[span]], total_occurrences=1, pages=[1])
            for index, span in enumerate([graphic, text, crossing])]
        for action in ("pseudonymize", "generalize"):
            output = Path(directory) / f"{action}.pdf"
            decisions = [{"cluster_id": clusters[0].cluster_id, "action": "remove"},
                         {"cluster_id": clusters[1].cluster_id, "action": action, "pseudonym": "ORG_REPLACEMENT"},
                         {"cluster_id": clusters[2].cluster_id, "action": action, "pseudonym": "ORG_OTHER"}]
            result = Redactor().redact_document(str(source), str(output), clusters, decisions)
            assert result["success"], result
            assert not Verifier().verify_occurrences(str(output), clusters, decisions)
            assert not Verifier().verify_graphic_regions(str(output), [graphic], clusters, decisions)
            assert not Verifier().verify_action_fidelity(str(output), clusters, decisions)
            with pymupdf.open(output) as pdf:
                assert not pdf[0].get_text().strip()
                assert max(pdf[0].get_pixmap(clip=pymupdf.Rect(101, 101, 299, 199)).samples) == 0
        hidden = Path(directory) / "overlay-only.pdf"
        with pymupdf.open(source) as pdf:
            pdf[0].draw_rect(pymupdf.Rect(graphic.image_bbox), color=None, fill=(0, 0, 0), width=0)
            pdf.save(hidden)
        assert Verifier().verify_graphic_regions(str(hidden), [graphic], clusters, decisions)


def test_visual_identity_reviews_later_pages_after_page_failure() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pymupdf

    from spec_redaction.detection.visual_identity import VisualIdentityDetector

    with TemporaryDirectory() as directory:
        source = Path(directory) / "pages.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page()
            pdf.save(source)
        detector = VisualIdentityDetector(
            SimpleNamespace(deployment_name="offline", api_version="offline"),
            directory,
            cache_enabled=False,
        )
        detector._page_candidates = Mock(return_value=[])
        detector._review_page = Mock(side_effect=[
            ValueError("Crop classification could not clear anchor_1"),
            [{"kind": "logo", "bbox": [50, 850, 150, 950]}],
        ])
        result = detector.detect(str(source), SimpleNamespace(spans=[]))
        assert result["success"] is False
        assert result["failures"] == [{
            "page": 1, "error": "Crop classification could not clear anchor_1",
        }]
        assert detector._review_page.call_count == 2
        assert result["reviewed_pages"] == [2]
        assert len(result["findings"]) == 1
        assert result["findings"][0].spans[0].page_number == 2


def test_visual_identity_verification_failures_use_graphic_repair() -> None:
    from unittest.mock import Mock

    old = Span(text="[visual_logo_page_1_1]", start_char=1000, end_char=1022,
        page_number=1, block_number=100, bbox=[100, 100, 300, 300], is_ocr=True,
        image_bbox=[100, 100, 300, 300], image_kind="identity_graphic", image_word_count=1)
    corrected = old.model_copy(update={"bbox": [100, 100, 180, 160], "image_bbox": [100, 100, 180, 160]})
    source_seal = old.model_copy(update={"text": "[professional_seal]", "image_kind": "professional_seal"})
    retained = old.model_copy(update={"text": "[visual_logo_page_2_1]", "page_number": 2})
    cluster = EntityCluster(cluster_id="old_visual", canonical_text=old.text,
        entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0, proposed_action=ActionType.REMOVE,
        spans=[old, retained], occurrences=[[old], [retained]], total_occurrences=2, pages=[1, 2])
    finding = Finding(entity_text=corrected.text, entity_type=EntityType.NAMED_SUPPLIER,
        source=DetectionSource.RULE, confidence=1.0, spans=[corrected], occurrences=[[corrected]])
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.settings_config = {"detection": {"visual_identity_enabled": True},
                                "safety": {"autonomous_repair_max_attempts": 1}}
    pipeline._required_graphic_regions = [source_seal, old, retained]
    pipeline._review_visual_identities = Mock(return_value={"success": True, "findings": [finding],
                                                           "reviewed_pages": [1], "failures": []})
    pipeline._run_application = Mock(return_value={"success": True})
    pipeline._run_verification = Mock(return_value={"success": True})
    result = pipeline._run_autonomous_repair("original.pdf", "output.pdf", _document("Ordinary text"),
        [cluster], [{"cluster_id": "old_visual", "action": "remove", "decision_maker": "auto"}],
        {"success": True}, {"success": False, "issues": ["Identity graphic vector paths remain on page 1"]}, {})
    assert result["verification"]["success"], result
    assert result["attempts"][0]["review"]["repair_kind"] == "graphic"
    assert pipeline._review_visual_identities.call_args.kwargs["page_numbers"] == {1}
    assert pipeline._run_application.call_args.args[0] == "original.pdf"
    assert pipeline._required_graphic_regions == [source_seal, retained, corrected]
    assert next(item for item in result["clusters"] if item.cluster_id == "old_visual").spans == [retained]


def test_graphic_clusters_keep_distinct_source_locations_and_stable_ids() -> None:
    from spec_redaction.clustering.clusterer import EntityClusterer

    findings = []
    for number in (1, 2):
        span = Span(text="[professional_seal]", start_char=number * 100, end_char=number * 100 + 19,
            page_number=number, block_number=100, bbox=[100, 100, 200, 200], is_ocr=True,
            image_bbox=[100, 100, 200, 200], image_kind="professional_seal", image_word_count=1)
        findings.append(Finding(entity_text=span.text, entity_type=EntityType.PROFESSIONAL_SEAL,
            source=DetectionSource.RULE, confidence=1.0, spans=[span], occurrences=[[span]]))
    clusters = EntityClusterer().cluster_findings(findings)
    assert len(clusters) == 2
    assert len({cluster.cluster_id for cluster in clusters}) == 2
    assert [cluster.pages for cluster in clusters] == [[1], [2]]
    assert [cluster.cluster_id for cluster in EntityClusterer().cluster_findings(findings)] == [cluster.cluster_id for cluster in clusters]


def test_inline_graphic_verification_inspects_pixels_beneath_blackout() -> None:
    import pymupdf
    from spec_redaction.verify.verifier import Verifier

    span = Span(text="[visual_logo_page_1_1]", start_char=0, end_char=22,
        page_number=1, block_number=100, bbox=[175, 175, 225, 225], is_ocr=True,
        image_bbox=[175, 175, 225, 225], image_kind="identity_graphic", image_word_count=1)
    with TemporaryDirectory() as directory:
        for sensitive in (False, True):
            path = Path(directory) / f"inline_{sensitive}.pdf"
            pixels = bytearray([255] * (8 * 8 * 3))
            if sensitive:
                for row in (3, 4):
                    for column in (3, 4):
                        offset = (row * 8 + column) * 3
                        pixels[offset:offset + 3] = bytes([0, 0, 255])
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=400, height=400)
                page.draw_rect(pymupdf.Rect(span.image_bbox), color=None, fill=(0, 0, 0))
                stream = (b"q 200 0 0 200 100 100 cm BI /W 8 /H 8 /CS /RGB /BPC 8 /F /AHx ID "
                          + pixels.hex().encode("ascii") + b"> EI Q\n")
                contents = page.get_contents()[0]
                pdf.update_stream(contents, stream + pdf.xref_stream(contents))
                pdf.save(path)
            with pymupdf.open(path) as pdf:
                assert pdf[0].get_image_info(xrefs=True)[0]["xref"] == 0
            issues = Verifier().verify_graphic_regions(str(path), [span])
            assert bool(issues) == sensitive, issues
            if sensitive:
                assert any("image pixels remain" in issue for issue in issues), issues


def test_complete_graphics_are_removed_independently_of_crossing_text_paths() -> None:
    import pymupdf
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "separate_passes.pdf"
        output = Path(directory) / "redacted.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=600, height=800)
            page.draw_circle((450, 650), 25, color=(0, 0, 1))
            page.draw_circle((75, 300), 22, color=(0, 0.6, 0))
            page.insert_text((60, 300), "Acme")
            word = page.get_text("words")[0]
            pdf.save(source)
        graphic = Span(text="[professional_seal]", start_char=1000, end_char=1019,
            page_number=1, block_number=100, bbox=[415, 613, 485, 683], is_ocr=True,
            image_bbox=[415, 613, 485, 683], image_kind="professional_seal", image_word_count=1)
        text = Span(text="Acme", start_char=0, end_char=4, page_number=1, bbox=list(word[:4]), is_ocr=True)
        clusters = [EntityCluster(cluster_id=f"pass_{index}", canonical_text=span.text,
            entity_type=EntityType.ARCHITECT_FIRM_NAME, confidence=1.0, proposed_action=ActionType.REMOVE,
            spans=[span], occurrences=[[span]], total_occurrences=1, pages=[1])
            for index, span in enumerate([graphic, text])]
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"} for cluster in clusters]
        result = Redactor().redact_document(str(source), str(output), clusters, decisions)
        assert result["success"], result
        assert not Verifier().verify_graphic_regions(str(output), [graphic])
        with pymupdf.open(source) as original, pymupdf.open(output) as redacted:
            clip = pymupdf.Rect(50, 275, 100, 283)
            assert original[0].get_pixmap(clip=clip).samples == redacted[0].get_pixmap(clip=clip).samples


def test_visual_identity_correction_transports_labeled_closeup_without_changing_source() -> None:
    import base64
    import json
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.llm.client import LLMClient
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "closeup.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.draw_circle((300, 130), 40, color=(0, 0, 1))
            pdf.save(source)
        before = source.read_bytes()
        response = {"review_complete": True, "unresolved": [], "regions": [{
            "kind": "logo", "confidence": "high", "anchor_ids": ["anchor_1"], "bbox": [600, 200, 900, 450]}]}
        sdk = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])
        client = LLMClient.__new__(LLMClient)
        client.deployment_name, client.api_version, client.max_tokens, client.temperature = "offline", "test", 4000, 0
        classified = SimpleNamespace(usage=sdk.usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"kind": "logo", "confidence": "high"})))])
        create = Mock(side_effect=[sdk, classified])
        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = VisualIdentityDetector(client, directory, cache_enabled=False).detect(str(source),
            extract_text_with_coordinates(str(source)), review_context={"issues": ["graphic remains"],
            "previous_regions": [{"page": 1, "bbox_pdf_points": [250, 80, 350, 180]}]})
        assert result["success"], result
        content = create.call_args_list[0].kwargs["messages"][0]["content"]
        assert len(content) == 3 and all(item["type"] == "image_url" for item in content[1:])
        assert all(item["image_url"]["url"].startswith("data:image/png;base64,") for item in content[1:])
        assert "FIRST image" in content[0]["text"]
        assert source.read_bytes() == before
        assert client._usage["api_calls"] == 2
        with pymupdf.open(source) as pdf:
            crop_content = create.call_args_list[1].kwargs["messages"][0]["content"]
            actual = pymupdf.Pixmap(base64.b64decode(crop_content[1]["image_url"]["url"].split(",", 1)[1]))
            native = pdf[0].get_pixmap(matrix=pymupdf.Matrix(8, 8),
                clip=pymupdf.Rect(251.5, 81.5, 348.5, 178.5), alpha=False)
            assert actual.samples == native.samples
            assert "entirely text" in crop_content[0]["text"]
            evidence, hint = VisualIdentityDetector(client, directory)._closeup_evidence(
                pdf[0], content[1]["image_url"]["url"], [], [pdf[0].rect])
            assert len(evidence) == 5 and "FOLLOWING" in hint
        unclear = SimpleNamespace(usage=sdk.usage, choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"review_complete": False, "unresolved": ["small unreadable seal"], "regions": []})))])
        create.side_effect = [unclear, sdk]
        retried = VisualIdentityDetector(client, directory, cache_enabled=False).detect(
            str(source), extract_text_with_coordinates(str(source)))
        assert retried["success"], retried
        assert len(create.call_args.kwargs["messages"][0]["content"]) == 3
        assert client._usage["api_calls"] == 4
        assert source.read_bytes() == before


def test_visual_identity_ignores_white_scan_backings_in_all_orientations() -> None:
    import numpy as np
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "backed-scans.pdf"
        output = Path(directory) / "removed.pdf"
        expected = []
        with pymupdf.open() as artwork, pymupdf.open() as pdf:
            form = artwork.new_page(width=400, height=300)
            logo = pymupdf.Rect(30, 30, 75, 65)
            form.draw_oval(logo, color=(0, 0, 0), fill=(0, 0, 0))
            form.insert_text((110, 50), "SUBCONTRACTORS AND SUPPLIERS", fontsize=12)
            form.insert_text((110, 95), "Phone Number:", fontsize=10)
            form.draw_line((110, 110), (370, 110), color=(0, 0, 0))
            for rotation in (0, 90, 180, 270):
                matrix = pymupdf.Matrix(1, 1).prerotate(rotation)
                bounds = form.rect * matrix
                rectangle = logo * matrix
                rectangle += (-bounds.x0, -bounds.y0, -bounds.x0, -bounds.y0)
                expected.append(rectangle)
                page = pdf.new_page(width=bounds.width, height=bounds.height)
                for top in range(0, int(bounds.height), 24):
                    page.draw_rect(pymupdf.Rect(5, top, bounds.width - 5, min(top + 23, bounds.height)),
                                   color=None, fill=(1, 1, 1))
                page.insert_image(page.rect, stream=form.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2).prerotate(rotation), alpha=False,
                ).tobytes("png"))
                center = page.rect.tl + (page.rect.width / 2, page.rect.height / 2)
                page.draw_rect(pymupdf.Rect(center.x - 20, center.y - 10, center.x + 20, center.y + 10),
                               color=(0, 0, 0), fill=(1, 1, 1))
            pdf.save(source)
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock())
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        responses = []
        with pymupdf.open(source) as pdf:
            for page, rectangle in zip(pdf, expected):
                candidates = detector._page_candidates(page, _document(""))
                anchors = [candidate for candidate in candidates
                           if detector._page_rect(page, candidate["bbox"]).intersects(rectangle)]
                assert anchors, (page.number, candidates)
                assert all(detector._page_rect(page, candidate["bbox"]).width < 60
                           and detector._page_rect(page, candidate["bbox"]).height < 60 for candidate in anchors)
                assert any(candidate["source"] == "vector" for candidate in candidates)
                responses.append({"review_complete": True, "unresolved": [], "regions": [{
                    "kind": "logo", "confidence": "high", "bbox": [0, 0, 1, 1],
                    "anchor_ids": [candidate["anchor_id"] for candidate in anchors],
                }]})
        client.call_with_retries.side_effect = responses
        result = detector.detect(str(source), _document(""))
        assert result["success"], result
        assert result["reviewed_pages"] == [1, 2, 3, 4]
        spans = [finding.spans[0] for finding in result["findings"]]
        cluster = EntityCluster(
            cluster_id="rotated-logos", canonical_text="[rotated_logos]",
            entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0, proposed_action=ActionType.REMOVE,
            spans=spans, occurrences=[[span] for span in spans], total_occurrences=4, pages=[1, 2, 3, 4],
        )
        decisions = [{"cluster_id": cluster.cluster_id, "action": "remove"}]
        assert Redactor().redact_document(str(source), str(output), [cluster], decisions)["success"]
        assert Verifier().verify_graphic_regions(str(output), spans, original_pdf=str(source)) == []
        with pymupdf.open(source) as original, pymupdf.open(output) as removed:
            for page, rewritten, span in zip(original, removed, spans):
                before = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                after = rewritten.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                target = ((pymupdf.Rect(span.image_bbox) + (-1, -1, 1, 1)) * pymupdf.Matrix(2, 2)).irect
                outside = np.ones((before.height, before.width), dtype=bool)
                outside[target.y0:target.y1, target.x0:target.x1] = False
                original_pixels = np.frombuffer(before.samples, dtype=np.uint8).reshape(before.height, before.width, 3)
                removed_pixels = np.frombuffer(after.samples, dtype=np.uint8).reshape(after.height, after.width, 3)
                assert np.array_equal(original_pixels[outside], removed_pixels[outside])


def test_visual_identity_does_not_use_image_tiles_as_graphic_bounds() -> None:
    import io
    import pymupdf
    from PIL import Image
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "tiles.pdf"
        output = Path(directory) / "removed.pdf"
        with pymupdf.open() as asset:
            page = asset.new_page(width=144, height=144)
            page.draw_polyline([(40, 60), (60, 90), (80, 60), (105, 95)], color=(0, 0, 1), width=2)
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            for row in range(2):
                for column in range(2):
                    tile = image.crop((column * 144, row * 144, (column + 1) * 144, (row + 1) * 144))
                    stream = io.BytesIO()
                    tile.save(stream, format="PNG")
                    page.insert_image(pymupdf.Rect(100 + column * 72, 100 + row * 72,
                        172 + column * 72, 172 + row * 72), stream=stream.getvalue())
            pdf.save(source)
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock())
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        document = _document("")
        with pymupdf.open(source) as pdf:
            candidates = detector._page_candidates(pdf[0], document)
            assert not any(candidate["source"] == "image" for candidate in candidates)
            candidate = next(candidate for candidate in candidates if candidate["source"] == "rendered_ink")
            rect = detector._page_rect(pdf[0], candidate["bbox"])
        assert rect.width < 90 and rect.height < 60 and rect.contains(pymupdf.Point(172, 172)), rect
        region_response = {"review_complete": True, "unresolved": [], "regions": [{
            "kind": "signature", "confidence": "high", "anchor_ids": [candidate["anchor_id"]],
            "bbox": [400, 400, 600, 600]}]}
        client.call_with_retries.side_effect = [region_response, {"kind": "signature", "confidence": "high"}]
        result = detector.detect(str(source), document, review_context={"issues": ["incomplete tile"],
            "previous_regions": [{"page": 1, "bbox_pdf_points": [172, 172, 244, 244]}]})
        assert result["success"], result
        span = result["findings"][0].spans[0]
        cluster = EntityCluster(cluster_id="tiled_signature", canonical_text=span.text,
            entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0, proposed_action=ActionType.REMOVE,
            spans=[span], occurrences=[[span]], total_occurrences=1, pages=[1])
        applied = Redactor().redact_document(str(source), str(output), [cluster],
            [{"cluster_id": cluster.cluster_id, "action": "remove"}])
        assert applied["success"], applied
        assert not Verifier().verify_graphic_regions(str(output), [span])
        with pymupdf.open(output) as pdf:
            samples = pdf[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).samples
            assert all(max(samples[index:index + 3]) - min(samples[index:index + 3]) <= 8
                       for index in range(0, len(samples), 3))


def test_visual_identity_can_correct_false_graphic_classification_of_plain_header() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "header.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.insert_text((40, 50), "Ordinary owner project header")
            pdf.save(source)
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock(side_effect=[
            {"review_complete": True, "unresolved": [], "regions": [{"kind": "logo", "confidence": "high",
             "anchor_ids": [], "bbox": [100, 90, 280, 150]}]},
            {"review_complete": True, "unresolved": [], "regions": []}]))
        result = VisualIdentityDetector(client, directory).detect(str(source), extract_text_with_coordinates(str(source)))
        assert result["success"] and not result["findings"], result
        assert client.call_with_retries.call_count == 2
        assert "FALSE POSITIVE" in client.call_with_retries.call_args.args[0]
        assert "OMIT it" in client.call_with_retries.call_args.args[0]


def test_visual_identity_uncertainty_schema_requires_source_locations() -> None:
    from spec_redaction.detection.visual_identity import VISUAL_SCHEMA

    uncertainty = VISUAL_SCHEMA["properties"]["unresolved"]["items"]
    assert uncertainty["type"] == "object"
    assert uncertainty["additionalProperties"] is False
    assert set(uncertainty["properties"]) == {"reason", "anchor_ids", "bbox"}
    assert set(uncertainty["required"]) == set(uncertainty["properties"])


def test_visual_identity_does_not_infer_locations_from_structured_reasons() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector

    with TemporaryDirectory() as directory, pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.insert_text((40, 50), "Ordinary owner project header")
        image = page.get_pixmap().tobytes("png")
        candidate = {"anchor_id": "anchor_1", "source": "rendered_ink",
                     "bbox": [100, 85, 480, 145], "source_text": "Ordinary owner project header"}
        client = SimpleNamespace(call_with_retries=Mock(return_value={
            "kind": "ordinary_text", "confidence": "high"}))
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        for location in (
            {"anchor_ids": [], "bbox": []},
            {"anchor_ids": ["anchor_999"], "bbox": []},
            {"anchor_ids": [], "bbox": [-10, 85, 480, 145]},
            {"anchor_ids": [], "bbox": [100, 85, float("nan"), 145]},
            {"anchor_ids": "anchor_1", "bbox": []},
        ):
            response = {"review_complete": False, "regions": [], "unresolved": [{
                "reason": "A potential graphic near anchor_1 needs review", **location}]}
            assert detector._clarify_candidates(page, image, response, [candidate]) == response
        client.call_with_retries.assert_not_called()
        candidates = [{**candidate, "anchor_id": f"anchor_{index}"} for index in range(1, 6)]
        over_budget = {"review_complete": False, "regions": [], "unresolved": [{
            "reason": "A localized potential identity needs crop review",
            "anchor_ids": [item["anchor_id"]], "bbox": []} for item in candidates]}
        assert detector._clarify_candidates(page, image, over_budget, candidates) == over_budget
        client.call_with_retries.assert_not_called()
        cleared = detector._clarify_candidates(page, image, over_budget, candidates, allow_blackout=True)
        assert cleared["review_complete"] and cleared["regions"] == []
        assert client.call_with_retries.call_count == 5


def test_visual_identity_clarifies_bounded_uncertain_source_candidates() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "unclear_header.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.insert_text((40, 50), "Ordinary owner project header")
            pdf.save(source)
        unclear = {"review_complete": False, "unresolved": ["anchor_1"], "regions": []}
        client = SimpleNamespace(deployment_name="offline", api_version="test",
            call_with_retries=Mock(side_effect=[unclear, unclear, unclear, {"kind": "ordinary_text", "confidence": "high"}]))
        result = VisualIdentityDetector(client, directory, cache_enabled=False).detect(
            str(source), extract_text_with_coordinates(str(source)))
        assert result["success"] and not result["findings"], result
        assert client.call_with_retries.call_count == 4
        assert "Classify ONLY" in client.call_with_retries.call_args.args[0]
        client.call_with_retries.side_effect = [unclear, unclear, unclear, {"kind": "uncertain", "confidence": "uncertain"}]
        assert not VisualIdentityDetector(client, directory, cache_enabled=False).detect(
            str(source), extract_text_with_coordinates(str(source)))["success"]
        localized = {"review_complete": False, "unresolved": ["Graphic [100, 85, 220, 145] is unclear"], "regions": []}
        client.call_with_retries.side_effect = [localized, localized, localized, {"kind": "ordinary_text", "confidence": "high"}]
        assert VisualIdentityDetector(client, directory, cache_enabled=False).detect(
            str(source), extract_text_with_coordinates(str(source)))["success"]
        client.call_with_retries.side_effect = None
        client.call_with_retries.return_value = {"kind": "redaction_fill", "confidence": "high"}
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        with pymupdf.open(source) as pdf:
            image = pdf[0].get_pixmap().tobytes("png")
            candidates = detector._page_candidates(pdf[0], extract_text_with_coordinates(str(source)))
            assert detector._clarify_candidates(pdf[0], image, unclear, candidates) == unclear
            cleared = detector._clarify_candidates(pdf[0], image, unclear, candidates, allow_blackout=True)
            assert cleared["review_complete"] and cleared["regions"] == []


def test_visual_identity_clarifies_complete_structured_source_regions() -> None:
    import base64
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "composite.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.draw_circle((65, 65), 20, color=(0, 0, 0))
            page.insert_text((100, 70), "Example organization")
            page.insert_text((40, 300), "Concrete shall meet ASTM C 150.")
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock())
        detector = VisualIdentityDetector(client, directory, cache_enabled=False)
        with pymupdf.open(source) as pdf:
            page = pdf[0]
            candidates = detector._page_candidates(page, document)
            symbol = next(candidate for candidate in candidates if candidate["source"] == "vector")
            lettering = next(candidate for candidate in candidates if "Example" in candidate["source_text"])
            bounds = detector._page_rect(page, symbol["bbox"]) | detector._page_rect(page, lettering["bbox"])
            normalized_bounds = detector._normalized(page, bounds)
            clip = (bounds + (-8, -8, 8, 8)) & page.rect
            scale = min(8, 1600 / max(clip.width, clip.height))
            expected_crop = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip,
                                           alpha=False).tobytes("png")
        unresolved = {"review_complete": False, "regions": [], "unresolved": [{
            "reason": "Potential composite branding beside the organization text",
            "anchor_ids": [symbol["anchor_id"], lettering["anchor_id"]], "bbox": []}]}
        for kind in ("ordinary_text", "logo", "uncertain"):
            client.call_with_retries.reset_mock()
            client.call_with_retries.side_effect = [unresolved, unresolved, unresolved, {
                "kind": kind, "confidence": "uncertain" if kind == "uncertain" else "high"}]
            result = detector.detect(str(source), document)
            assert client.call_with_retries.call_count == 4
            assert base64.b64decode(client.call_with_retries.call_args.kwargs[
                "image_data_url"].split(",", 1)[1]) == expected_crop
            assert result["success"] == (kind != "uncertain"), result
            if kind == "logo":
                assert len(result["findings"]) == 1, result
                actual = result["findings"][0].spans[0].image_bbox
                assert all(abs(value - expected) < 0.001 for value, expected in zip(actual, bounds))
            else:
                assert result["findings"] == [], result
        client.call_with_retries.reset_mock()
        localized = {"review_complete": False, "regions": [], "unresolved": [{
            "reason": "Potential branding across the complete proposed bounds",
            "anchor_ids": [], "bbox": normalized_bounds}]}
        client.call_with_retries.side_effect = [localized, localized, localized, {
            "kind": "logo", "confidence": "high"}]
        result = detector.detect(str(source), document)
        assert result["success"] and len(result["findings"]) == 1, result
        actual = result["findings"][0].spans[0].image_bbox
        assert all(abs(value - expected) < 0.001 for value, expected in zip(actual, bounds)), actual


def test_visual_identity_review_caches_complete_regions_and_blocks_uncertainty() -> None:
    import pymupdf
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.visual_identity import VisualIdentityDetector
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "visual.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "Ordinary technical requirements")
            page.draw_circle((150, 150), 25, color=(0, 0, 1))
            pdf.save(source)
        document = extract_text_with_coordinates(str(source))
        response = {"review_complete": True, "unresolved": [], "regions": [
            {"kind": "logo", "confidence": "high", "bbox": [180, 130, 300, 240]}]}
        client = SimpleNamespace(deployment_name="offline", api_version="test", call_with_retries=Mock(return_value=response))
        detector = VisualIdentityDetector(client, directory)
        first = detector.detect(str(source), document)
        assert first["success"] and first["findings"][0].spans[0].image_kind == "identity_graphic"
        assert detector.detect(str(source), document)["success"]
        assert client.call_with_retries.call_count == 1
        assert client.call_with_retries.call_args.kwargs["image_data_url"].startswith("data:image/png;base64,")
        for invalid in (
            {"review_complete": False, "unresolved": ["unreadable symbol"], "regions": []},
            {"review_complete": True, "unresolved": [], "regions": [{"kind": "logo", "confidence": "uncertain", "bbox": [10, 10, 20, 20]}]},
            {"review_complete": True, "unresolved": [], "regions": [{"kind": "logo", "confidence": "high", "bbox": [-10, 10, 20, 20]}]},
        ):
            client.call_with_retries.return_value = invalid
            assert not VisualIdentityDetector(client, directory, cache_enabled=False).detect(str(source), document)["success"]


def test_text_only_ingestion_does_not_create_graphic_targets() -> None:
    import pymupdf
    from unittest.mock import patch
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "register.pdf"
        with pymupdf.open() as asset, pymupdf.open() as pdf:
            graphic = asset.new_page(width=80, height=80)
            graphic.draw_circle((40, 40), 30, color=(0, 0, 1))
            page = pdf.new_page(width=400, height=400)
            for position, text in (((40, 40), "DESIGN PROFESSIONALS OF RECORD"),
                                   ((80, 90), "Architect"), ((80, 110), "Jane Example"),
                                   ((80, 130), "License No. 12345"),
                                   ((40, 310), "Concrete shall meet ASTM C 150.")):
                page.insert_text(position, text)
            page.insert_image(pymupdf.Rect(80, 150, 140, 210), stream=graphic.get_pixmap().tobytes("png"))
            pdf.save(source)
        assert any(span.image_kind == "professional_seal" for span in extract_text_with_coordinates(str(source)).spans)
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {"detection": {"visual_identity_enabled": False, "ocr_identity_images": True}}
        with patch("spec_redaction.ingestion.extractor._ocr_image_words", side_effect=AssertionError("No image OCR")), \
                patch("spec_redaction.ingestion.extractor._seal_register_regions", side_effect=AssertionError("No graphic targets")):
            result = pipeline._run_ingestion(str(source))
        assert result["success"], result
        assert result["document"].spans and all(
            span.image_kind is None and not span.is_ocr for span in result["document"].spans)
        assert "Jane" in [span.text for span in result["document"].spans]


def test_visual_identity_pipeline_removes_artwork_and_blocks_uncleared_pages() -> None:
    import json
    import pymupdf
    import yaml
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from spec_redaction.llm.client import LLMClient
    from spec_redaction.verify.verifier import Verifier

    response = {"review_complete": True, "unresolved": [], "regions": [
        {"kind": "logo", "confidence": "high", "anchor_ids": ["anchor_1"], "bbox": [625, 250, 875, 500]},
        {"kind": "digital_signature", "confidence": "high", "anchor_ids": ["anchor_2"], "bbox": [625, 550, 875, 700]},
    ]}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = root / "configs"
        config.mkdir()
        for name in ("policy.yaml", "rules.yaml"):
            (config / name).write_text((ROOT / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8")
        settings = yaml.safe_load((ROOT / "configs/settings.yaml").read_text(encoding="utf-8"))
        settings["detection"].update(semantic_identity_enabled=False, ocr_identity_images=False, visual_identity_enabled=True)
        settings["safety"]["autonomous_repair_max_attempts"] = 0
        settings["paths"] = {key: str(root / key) for key in settings["paths"]}
        settings["paths"]["llm_costing_csv"] = str(root / "usage.csv")
        (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        source = root / "visual.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.insert_text((40, 310), "Concrete shall meet ASTM C 150.")
            page.draw_circle((300, 150), 40, color=(0, 0, 1))
            page.add_stamp_annot(pymupdf.Rect(250, 220, 350, 280))
            pdf.save(source)
        client = LLMClient.__new__(LLMClient)
        client.deployment_name = "offline"
        client.api_version = "test"
        client.azure_endpoint = "offline"
        client.max_tokens = 4000
        client.temperature = 0
        client.client = MagicMock()
        sdk_response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_tokens_details=None),
                                       choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])
        residual_response = {"review_complete": True, "unresolved": [], "regions": []}

        def completion(**kwargs):
            prompt = kwargs["messages"][0]["content"][0]["text"]
            if "Classify ONLY" in prompt:
                return SimpleNamespace(usage=sdk_response.usage, choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps({"kind": "logo", "confidence": "high"})))])
            if "REDACTED OUTPUT AUDIT" in prompt:
                return SimpleNamespace(usage=sdk_response.usage,
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(residual_response)))])
            return sdk_response

        client.client.chat.completions.create.side_effect = completion
        with patch("spec_redaction.pipeline.LLMClient", return_value=client):
            pipeline = RedactionPipeline(str(config), use_cache=False)
        text_only_source = root / "text-source.pdf"
        with pymupdf.open(source) as pdf:
            logo = pdf[0].get_pixmap(clip=pymupdf.Rect(250, 100, 350, 200)).tobytes("png")
            pdf[0].insert_image(pymupdf.Rect(80, 100, 180, 200), stream=logo)
            pdf[0].insert_text((40, 340), "Contact: owner@example.invalid")
            pdf.save(text_only_source)
        pipeline._run_detection = lambda document: {"success": True, "findings": [Finding(
            entity_text=span.text, entity_type=EntityType.EMAIL_ADDRESS,
            source=DetectionSource.RULE, confidence=1.0, rule_auto_eligible=True,
            spans=[span],
        ) for span in document.spans if span.text == "owner@example.invalid"], "profile": {}}
        pipeline.settings_config["detection"]["visual_identity_enabled"] = False
        text_only_output = root / "text-only.pdf"
        with patch("spec_redaction.pipeline.VisualIdentityDetector", side_effect=AssertionError("No visual LLM")):
            text_only = pipeline.process_document(str(text_only_source), str(text_only_output), mode="autonomous")
        assert text_only["success"] and text_only["visual_llm"] is False, text_only.get("errors")
        assert text_only["llm_usage"]["api_calls"] == 0
        assert "visual_identity" not in text_only["stages"]
        with pymupdf.open(text_only_source) as original, pymupdf.open(text_only_output) as rewritten:
            assert "owner@example.invalid" not in rewritten[0].get_text()
            for clip in (pymupdf.Rect(250, 100, 350, 200), pymupdf.Rect(250, 220, 350, 280),
                         pymupdf.Rect(80, 100, 180, 200)):
                assert original[0].get_pixmap(clip=clip).samples == rewritten[0].get_pixmap(clip=clip).samples
        prepared_text = pipeline.process_document(str(text_only_source), str(root / "text-hitl.pdf"), mode="hitl")
        from spec_redaction.review.session import ReviewSession

        assert ReviewSession.load(prepared_text["session_dir"]).load_metadata()["visual_llm"] is False
        pipeline.settings_config["detection"]["visual_identity_enabled"] = True
        with patch("spec_redaction.pipeline.VisualIdentityDetector", side_effect=AssertionError("Saved text-only mode")):
            finalized_text = pipeline.finalize_session(prepared_text["session_dir"])
        assert finalized_text["success"] and finalized_text["visual_llm"] is False, finalized_text
        assert pipeline.settings_config["detection"]["visual_identity_enabled"] is True
        output = root / "removed.pdf"
        result = pipeline.process_document(str(source), str(output), mode="autonomous")
        assert result["success"], result.get("errors")
        assert result["stages"]["visual_identity"]["reviewed_pages"] == [1]
        assert result["llm_usage"]["api_calls"] == 2 and result["llm_usage"]["input_tokens"] == 200
        assert result["stages"]["verification"]["visual_output_review"]["reviewed_pages"] == [1]
        message = client.client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        assert message[1]["type"] == "image_url"
        assert Verifier().verify_graphic_regions(str(output), pipeline._required_graphic_regions) == []
        assert Verifier().verify_graphic_regions(str(source), pipeline._required_graphic_regions)
        with pymupdf.open(output) as pdf:
            assert "ASTM C 150" in pdf[0].get_text()
            assert not list(pdf[0].annots() or [])
        overlay = root / "overlay-only.pdf"
        with pymupdf.open(source) as pdf:
            for span in pipeline._required_graphic_regions:
                pdf[0].draw_rect(span.bbox, color=None, fill=(0, 0, 0), overlay=True)
            pdf.save(overlay)
        assert any("vector paths" in issue or "annotation" in issue
                   for issue in Verifier().verify_graphic_regions(str(overlay), pipeline._required_graphic_regions))
        prepared = pipeline.process_document(str(source), str(root / "hitl.pdf"), mode="hitl")
        assert prepared["success"] and prepared["pending_review"]
        pipeline.settings_config["detection"]["visual_identity_enabled"] = False
        finalized = pipeline.finalize_session(prepared["session_dir"])
        assert finalized["success"], finalized
        assert finalized["visual_llm"] is True
        assert pipeline.settings_config["detection"]["visual_identity_enabled"] is False
        pipeline.settings_config["detection"]["visual_identity_enabled"] = True
        assert finalized["llm_usage"]["api_calls"] == 2
        from spec_redaction.review.session import ReviewSession

        legacy = ReviewSession.create(root / "legacy", input_path=str(source), output_path=str(root / "legacy.pdf"))
        legacy.save_clusters([])
        upgraded = pipeline.finalize_session(str(legacy.directory))
        assert upgraded["success"], upgraded
        assert len(legacy.load_clusters()) == 2
        assert Verifier().verify_graphic_regions(str(root / "legacy.pdf"), pipeline._required_graphic_regions) == []
        original_response = sdk_response.choices[0].message.content
        sdk_response.choices[0].message.content = json.dumps({
            "review_complete": False, "regions": [], "unresolved": [{
                "reason": "A source-backed graphic needs crop clarification",
                "anchor_ids": region["anchor_ids"], "bbox": []} for region in response["regions"]]})
        recovered_output = root / "recovered.pdf"
        recovered = pipeline.process_document(str(source), str(recovered_output), mode="autonomous")
        assert recovered["success"] and recovered_output.is_file(), recovered.get("errors")
        assert recovered["stages"]["verification"]["success"]
        assert recovered["llm_usage"]["api_calls"] == 6
        assert len(pipeline._required_graphic_regions) == 2
        assert "failure_report_path" not in recovered
        sdk_response.choices[0].message.content = original_response
        residual_response = response
        unapproved = root / "remaining-graphic.pdf"
        remaining = pipeline.process_document(str(source), str(unapproved), mode="autonomous")
        assert not remaining["success"] and not unapproved.exists()
        assert any("Visible identity graphic remains" in issue for issue in remaining["stages"]["verification"]["issues"])
        assert remaining["llm_usage"]["api_calls"] == 4
        sdk_response.choices[0].message.content = json.dumps({"review_complete": False, "unresolved": ["faint unknown mark"], "regions": []})
        blocked = root / "blocked.pdf"
        failure = pipeline.process_document(str(source), str(blocked), mode="autonomous")
        assert not failure["success"] and not blocked.exists()
        assert failure["stages"]["visual_identity"]["failures"]
        assert failure["llm_usage_record"]["status"] == "failed" and failure["llm_usage"]["api_calls"] == 3
        report_path = Path(failure["failure_report_path"])
        assert report_path.parent == Path(settings["paths"]["reports_dir"]) / "runs"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["outcome"] == "failed_before_output_creation"
        assert report["failed_stage"] == "visual_identity"
        assert report["run_id"] == failure["llm_usage_record"]["run_id"]
        assert report["output_created"] is False and report["quarantine_output"] is None
        diagnostic = report["visual_identity"]["failures"][0]
        assert diagnostic["page"] == 1 and diagnostic["whole_page_attempts"] == 3
        assert diagnostic["unresolved"] == ["faint unknown mark"]
        assert diagnostic["crop_recovery_attempted"] is True and diagnostic["crop_requests"] == 0
        assert "quarantine_output" not in failure
        blocked.write_bytes(source.read_bytes())
        existing_output = blocked.read_bytes()
        second_failure = pipeline.process_document(str(source), str(blocked), mode="autonomous")
        assert not second_failure["success"] and blocked.read_bytes() == existing_output
        assert second_failure["failure_report_path"] != str(report_path)
        assert "quarantine_output" not in second_failure
        assert report_path.read_text(encoding="utf-8")
        with patch("spec_redaction.pipeline.atomic_write_text", side_effect=PermissionError("report is unwritable")):
            report_failure = pipeline.process_document(str(source), str(blocked), mode="autonomous")
        assert not report_failure["success"] and report_failure["errors"] == failure["errors"]
        assert "report is unwritable" in report_failure["failure_report_error"]
        assert "failure_report_path" not in report_failure and blocked.read_bytes() == existing_output


def test_logo_verification_preserves_source_form_divider_at_blank_image_border() -> None:
    import pymupdf
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "form-divider.pdf"
        output = Path(directory) / "removed.pdf"
        target = pymupdf.Rect(495.15, 24.8, 588.4, 68)
        with pymupdf.open() as artwork:
            page = artwork.new_page(width=400, height=180)
            page.insert_text((30, 95), "Example", fontsize=54)
            logo = page.get_pixmap(alpha=False).tobytes("png")
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=612, height=792)
            page.insert_image(target, stream=logo, keep_proportion=False)
            page.draw_line((36, 67), (576, 67), width=1.5)
            page.insert_text((36, 90), "Project                            RFI Number")
            pdf.save(source)
        span = Span(text="[visual_logo]", start_char=0, end_char=13, page_number=1,
                    bbox=list(target), image_bbox=list(target), image_word_count=1,
                    is_ocr=True, image_kind="identity_graphic")
        cluster = EntityCluster(cluster_id="graphic", canonical_text=span.text,
                                entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0,
                                proposed_action=ActionType.REMOVE, spans=[span], occurrences=[[span]],
                                total_occurrences=1, pages=[1])
        decisions = [{"cluster_id": "graphic", "action": "remove"}]
        assert Redactor().redact_document(str(source), str(output), [cluster], decisions)["success"]
        issues = Verifier().verify_graphic_regions(str(output), [span], original_pdf=str(source))
        assert issues == [], issues
        assert Verifier().verify_graphic_regions(str(output), [span])
        assert Verifier().verify_graphic_regions(str(source), [span], original_pdf=str(source))
        with pymupdf.open(source) as original, pymupdf.open(output) as removed:
            clip = pymupdf.Rect(30, 64, 490, 70)
            assert original[0].get_pixmap(clip=clip).samples == removed[0].get_pixmap(clip=clip).samples
            assert "RFI Number" in removed[0].get_text()


def test_source_form_divider_recognition_rejects_ambiguous_paths() -> None:
    import pymupdf
    from spec_redaction.verify.verifier import Verifier

    target = pymupdf.Rect(100, 50, 180, 90)
    with pymupdf.open() as artwork:
        asset = artwork.new_page(width=80, height=40)
        asset.draw_rect((20, 10, 60, 25), color=None, fill=(0, 0, 0))
        blank_border = asset.get_pixmap(alpha=False).tobytes("png")
        asset.draw_rect((0, 37, 80, 40), color=None, fill=(0, 0, 0))
        ink_border = asset.get_pixmap(alpha=False).tobytes("png")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=200)
        page.insert_image(target, stream=blank_border)
        page.draw_line((20, 89), (280, 89), width=1.5)
        page.draw_line((20, 70), (280, 70), width=1.5)
        page.draw_line((110, 89), (170, 89), width=1.5)
        page.draw_line((20, 51), (280, 51), width=3)
        page.draw_line((20, 60), (280, 89), width=1)
        page.draw_circle((150, 89), 10)
        drawings = page.get_drawings()
        assert Verifier._source_form_divider(drawings[0], target, page)
        assert all(not Verifier._source_form_divider(drawing, target, page) for drawing in drawings[1:])
        changed_width = {**drawings[0], "width": 1}
        assert not Verifier._source_form_divider(changed_width, target, page)
        shifted = {**drawings[0], "rect": drawings[0]["rect"] + (0, 0.1, 0, 0.1),
                   "items": [("l", pymupdf.Point(20, 89.1), pymupdf.Point(280, 89.1))]}
        assert not Verifier._source_form_divider(shifted, target, page)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=200)
        page.insert_image(target, stream=ink_border)
        page.draw_line((20, 89), (280, 89), width=1.5)
        assert not Verifier._source_form_divider(page.get_drawings()[0], target, page)


def test_actual_permit_logo_verification_preserves_page_19_form_divider() -> None:
    import hashlib
    import pymupdf
    from unittest import SkipTest
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    specification = ROOT / "data/input/permit pdf part 1.pdf"
    if not specification.exists():
        raise SkipTest("Optional permit PDF is not present")
    original_hash = hashlib.sha256(specification.read_bytes()).hexdigest()
    with TemporaryDirectory() as directory:
        source = Path(directory) / "rfi.pdf"
        output = Path(directory) / "removed.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=18, to_page=18)
            pdf.save(source)
        target = [495.1499938964844, 24.799999237060547, 588.4000244140625, 68]
        span = Span(text="[visual_logo]", start_char=0, end_char=13, page_number=1,
                    bbox=target, image_bbox=target, image_word_count=1, is_ocr=True,
                    image_kind="identity_graphic")
        cluster = EntityCluster(cluster_id="graphic", canonical_text=span.text,
                                entity_type=EntityType.NAMED_SUPPLIER, confidence=1.0,
                                proposed_action=ActionType.REMOVE, spans=[span], occurrences=[[span]],
                                total_occurrences=1, pages=[1])
        decisions = [{"cluster_id": "graphic", "action": "remove"}]
        assert Redactor().redact_document(str(source), str(output), [cluster], decisions)["success"]
        assert Verifier().verify_graphic_regions(str(output), [span], original_pdf=str(source)) == []
        assert Verifier().verify_occurrences(str(output), [cluster], decisions, original_pdf=str(source)) == []
        assert Verifier().verify_graphic_regions(str(source), [span], original_pdf=str(source))
        overlay = Path(directory) / "overlay-only.pdf"
        with pymupdf.open(source) as pdf:
            pdf[0].draw_rect(target, color=None, fill=(0, 0, 0))
            pdf.save(overlay)
        assert any("image pixels remain" in issue for issue in Verifier().verify_graphic_regions(
            str(overlay), [span], original_pdf=str(source)))
        with pymupdf.open(source) as original, pymupdf.open(output) as removed:
            clip = pymupdf.Rect(30, 64, 490, 70)
            assert original[0].get_pixmap(clip=clip).samples == removed[0].get_pixmap(clip=clip).samples
            assert "RFI Number" in removed[0].get_text()
    assert hashlib.sha256(specification.read_bytes()).hexdigest() == original_hash


def test_graphic_paths_crossing_target_bounds_are_preserved_and_block_release() -> None:
    import pymupdf
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "crossing-path.pdf"
        output = Path(directory) / "removed.pdf"
        bounds = [250, 100, 350, 200]
        span = Span(text="[visual_logo]", start_char=0, end_char=13, page_number=1,
                    bbox=bounds, image_bbox=bounds, image_word_count=1, is_ocr=True, image_kind="identity_graphic")
        cluster = EntityCluster(cluster_id="graphic", canonical_text=span.text, entity_type=EntityType.NAMED_SUPPLIER,
                                confidence=1.0, proposed_action=ActionType.REMOVE, spans=[span], occurrences=[[span]],
                                total_occurrences=1, pages=[1])
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=400, height=400)
            page.draw_circle((300, 150), 40)
            page.draw_line((20, 150), (380, 150))
            pdf.save(source)
        result = Redactor().redact_document(str(source), str(output), [cluster], [{"cluster_id": "graphic", "action": "remove"}])
        assert result["success"]
        assert any("vector paths" in issue for issue in Verifier().verify_graphic_regions(str(output), [span]))
        with pymupdf.open(source) as original, pymupdf.open(output) as redacted:
            clip = pymupdf.Rect(15, 140, 200, 160)
            assert original[0].get_pixmap(clip=clip).samples == redacted[0].get_pixmap(clip=clip).samples


def test_professional_seal_regions_survive_full_pipeline_and_stale_keeps() -> None:
    import shutil
    import pymupdf
    import yaml
    from unittest import SkipTest
    from unittest.mock import patch

    specification = ROOT / "data/input/Specs.pdf"
    if not specification.exists():
        raise SkipTest("Optional real professional seals PDF is not present")

    class ClientStub:
        deployment_name = "professional-register-test"
        api_version = "offline-test"

        def reset_usage(self):
            pass

        def usage_snapshot(self):
            return {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                    "api_calls": 0, "missing_usage_responses": 0}

        def call_with_retries(self, *_args):
            raise AssertionError("Source-backed professional records must not need another LLM verdict")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = root / "configs"
        config.mkdir()
        for name in ("policy.yaml", "rules.yaml"):
            shutil.copy2(ROOT / "configs" / name, config / name)
        settings = yaml.safe_load((ROOT / "configs/settings.yaml").read_text(encoding="utf-8"))
        settings["detection"].update(semantic_identity_enabled=False, ocr_identity_images=True, visual_identity_enabled=False)
        settings["safety"]["autonomous_repair_max_attempts"] = 0
        settings["paths"] = {key: str(root / key) for key in settings["paths"]}
        settings["paths"]["llm_costing_csv"] = str(root / "usage.csv")
        (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        source = root / "seals-page.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=0, to_page=0)
            pdf.save(source)
        with patch("spec_redaction.pipeline.LLMClient", return_value=ClientStub()):
            pipeline = RedactionPipeline(str(config))

        def detection(document):
            findings = pipeline.rule_detector.detect(document)
            for name in ("Neil Sheehan", "Nicholas Torres"):
                for finding in list(findings):
                    if finding.entity_text == name:
                        findings.append(finding.model_copy(update={
                            "entity_type": EntityType.MATERIALS_PRODUCTS,
                            "learned_action": ActionType.KEEP, "source": DetectionSource.LLM,
                            "llm_action": ActionType.KEEP, "llm_confidence": "high",
                            "evidence": {"lexicon": True, "lexicon_source": "llm"},
                        }))
            for name, entity_type, parts in (
                ("SNHA, A Woolpert company", EntityType.ARCHITECT_FIRM_NAME, {"SNHA,", "A", "Woolpert", "company"}),
                ("Chavez Grieves Consulting Engineers, Inc", EntityType.ENGINEER_FIRM_NAME,
                 {"Chavez", "Grieves", "Consulting", "Engineers,", "Inc"}),
            ):
                spans = [span for span in document.spans if span.text in parts and span.bbox[0] >= 144]
                findings.append(Finding(
                    entity_text=name, entity_type=entity_type, source=DetectionSource.RULE,
                    confidence=0.99, spans=spans, occurrences=[spans],
                    learned_action=ActionType.PSEUDONYMIZE, rule_auto_eligible=True,
                ))
            return {"success": True, "findings": findings, "profile": {}}

        pipeline._run_detection = detection
        for style in (None, "blackout"):
            output = root / f"{style or 'normal'}.pdf"
            result = pipeline.process_document(str(source), str(output), mode="autonomous", redaction_style=style)
            assert result["success"], result.get("errors")
            assert result["stages"]["verification"]["success"], result["stages"]["verification"]
            with pymupdf.open(output) as pdf:
                text = pdf[0].get_text()
                assert all(word not in text for word in ("Neil", "Sheehan", "Nicholas", "Torres", "65334", "63713"))
                assert text.count("design professionals of record.") == 2
                assert "Responsible for Divisions 01-49" in text
                assert "Responsible for Divisions 03, 05, 31" in text
                assert "DESIGN PROFESSIONALS OF RECORD" in text


def test_seal_page_does_not_make_unrelated_images_sensitive() -> None:
    import pymupdf

    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        source = Path(directory) / "ordinary-diagram.pdf"
        with pymupdf.open() as image_pdf:
            page = image_pdf.new_page(width=100, height=100)
            page.draw_circle(pymupdf.Point(50, 50), 30, color=(0, 0, 0))
            image = page.get_pixmap().tobytes("png")
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "SEALS PAGE")
            page.insert_text((72, 120), "Detail No.12345")
            page.insert_image(pymupdf.Rect(72, 150, 172, 250), stream=image)
            page.insert_text((300, 120), "License No.54321")
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=False)
        assert not any(span.image_kind == "professional_seal" for span in document.spans)


def test_common_keywords_receive_semantic_review_across_wrong_sensitive_types() -> None:
    from spec_redaction.detection.propagator import AliasPropagator

    document = _document("Inspection requirements apply.\nProject record documents.\nOwner: General Electric")
    types = {"Inspection": "role_name_combos", "Project": "project_name", "General Electric": "owner_client_name"}

    class ProfilerStub:
        def cached_profile(self, _document):
            return {"entities": [{"canonical": term, "entity_type": entity_type, "aliases": []}
                                 for term, entity_type in types.items()]}

    class VerifierStub:
        failures = []
        considered_but_kept = []

        def __init__(self):
            self.reviewed = []

        def verify_candidates(self, candidates, document_context=None):
            assert document_context["review_purpose"] == "semantic_identity_gate"
            self.reviewed.extend(finding.entity_text for finding in candidates)
            return [finding.model_copy(update={
                "source": DetectionSource.LLM, "confidence": 0.99, "learned_action": None,
                "entity_type": EntityType.OWNER_CLIENT_NAME if finding.entity_text == "General Electric"
                else EntityType.EXECUTION_REQUIREMENTS,
                "llm_action": ActionType.PSEUDONYMIZE if finding.entity_text == "General Electric" else ActionType.KEEP,
                "entity_id": None, "evidence": {**finding.evidence, "original_entity_type": types[finding.entity_text]},
            }) for finding in candidates]

    with TemporaryDirectory() as directory:
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
        pipeline.learned_lexicon = LearnedLexicon(Path(directory) / "lexicon.jsonl")
        pipeline.profiler = ProfilerStub()
        pipeline.alias_propagator = AliasPropagator()
        pipeline.llm_detector = VerifierStub()
        pipeline.policy_engine = PolicyEngine()
        result = pipeline._run_detection(document)
    assert result["success"], result
    assert set(pipeline.llm_detector.reviewed) == set(types), pipeline.llm_detector.reviewed
    targets = {finding.entity_text for finding in result["findings"]
               if pipeline.policy_engine.get_action_for_finding(finding) != ActionType.KEEP}
    assert targets == {"General Electric"}, targets


def test_generic_technical_usage_is_preserved_without_allowlisting_identity_words() -> None:
    document = _document(
        "The designated Mechancial and Electrical Coordinator shall coordinate the Work.\n"
        "Process Equipment, Utiliites and Integration: Division 15.\n"
        "Provide Mechanical, Electrical, Plumbing and Communications systems.\n"
        "Testing, Inspection, Coordination and Installation requirements apply.\n"
        "Manufacturer: Mechanical LLC\n"
        "Supplier: Utilities Systems Inc.\n"
        "Owner: General Electric\n"
        "Project Name: The Mechanical Upgrade\n"
    )
    generic_lines = {0, 1, 2, 3}
    findings = []
    words = {
        "mechancial", "electrical", "coordinator", "utiliites", "integration",
        "mechanical", "plumbing", "communications", "testing", "inspection",
        "coordination", "installation",
    }
    for span in document.spans:
        if span.block_number in generic_lines and span.text.rstrip(",.:").casefold() in words:
            findings.append(Finding(
                entity_text=span.text, entity_type=EntityType.ROLE_NAME_COMBOS,
                source=DetectionSource.LLM, confidence=0.99, llm_action=ActionType.REMOVE,
                spans=[span], occurrences=[[span]],
            ))
    for line_number in (4, 5, 6, 7):
        spans = [span for span in document.spans if span.block_number == line_number and span.word_number > 0]
        findings.append(Finding(
            entity_text=" ".join(span.text for span in spans),
            entity_type=EntityType.OWNER_CLIENT_NAME, source=DetectionSource.LLM,
            confidence=0.99, llm_action=ActionType.PSEUDONYMIZE,
            spans=spans, occurrences=[spans],
        ))
    for finding in list(findings):
        if finding.entity_text in {"Mechancial", "Utiliites"}:
            findings.append(finding.model_copy(update={
                "entity_type": EntityType.MATERIALS_PRODUCTS,
                "llm_action": ActionType.KEEP, "llm_confidence": "high",
            }))
    guarded = PolicyEngine.preserve_generic_technical_usage(findings, document)
    policy = PolicyEngine()
    remaining = [finding for finding in guarded if policy.get_action_for_finding(finding) != ActionType.KEEP]
    assert {finding.entity_text for finding in remaining} == {
        "Mechanical LLC", "Utilities Systems Inc.", "General Electric", "Name: The Mechanical Upgrade",
    }, [(finding.entity_text, policy.get_action_for_finding(finding)) for finding in guarded]
    protected = {span.start_char for finding in guarded
                 if finding.evidence.get("protected_generic_usage") for span in finding.spans}
    assert all(span.start_char in protected for finding in findings
               if finding.spans[0].block_number in generic_lines for span in finding.spans)


def test_generic_technical_guard_handles_reference_labels_compounds_and_footnotes() -> None:
    from spec_redaction.models.document import ZoneType

    document = _document(
        "Earthwork related to utility installation; see Section 31 23 33.\n"
        "Trenching and Backfilling.\n"
        "Geotechnical Report: Example Project prepared by Acme Engineering LLC\n"
        "Section 19, Earthwork.\n"
        "Maintenance Period for Trees, Shrubs, Groundcover, Vines and Plants.\n"
        "Moisture Content2\n"
        "Manufacturer: Earthwork LLC\n"
        "Inspection requirements apply.\n"
        "Manufacturer: Content2\n"
        "Materials Content2 equipment.\n"
        "Trenching and backfill for underground piping and conduit.\n"
    )
    document.page_heights = [792.0]
    for span in document.spans:
        span.zone = ZoneType.BODY
        span.bbox = [72, 200, 150, 212]
        if span.block_number == 1:
            span.block_number = 0
            span.line_number = 1
        if span.text == "Content2" and span.block_number == 5:
            span.zone = ZoneType.MARGIN
            span.bbox = [540, 420, 580, 432]
            span.has_superscript_suffix = True
    findings = []
    for blocks, text in (
        ({0}, "Earthwork"), ({0}, "Trenching"), ({2}, "Geotechnical Report:"),
        ({3}, "Earthwork."), ({4}, "Groundcover,"), ({5}, "Content2"),
        ({10}, "Trenching"),
        ({6}, "Earthwork LLC"), ({7}, "Inspection"), ({8}, "Content2"),
        ({9}, "Content2"),
    ):
        spans = [span for span in document.spans
                 if span.block_number in blocks and span.text in text.split()]
        assert spans, text
        findings.append(Finding(
            entity_text=text, entity_type=EntityType.NAMED_SUPPLIER,
            source=DetectionSource.LLM, confidence=0.99, llm_action=ActionType.REMOVE,
            spans=spans, occurrences=[spans],
            evidence={"lexicon_source": "human"} if text == "Inspection" else {},
        ))
    guarded = PolicyEngine.preserve_generic_technical_usage(findings, document)
    engine = PolicyEngine()
    remaining = {finding.entity_text for finding in guarded
                 if engine.get_action_for_finding(finding) != ActionType.KEEP}
    assert remaining == {"Earthwork LLC", "Inspection", "Content2"}, remaining
    protected = {span.start_char for finding in guarded
                 if finding.evidence.get("protected_generic_usage") for span in finding.spans}
    assert all(span.start_char in protected for finding in findings[:7] for span in finding.spans)
    assert not any(span.start_char in protected for finding in findings[7:] for span in finding.spans)

    import fitz
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates

    with TemporaryDirectory() as directory:
        path = Path(directory) / "footnote.pdf"
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 84), "Moisture")
        page.insert_text((72, 105), "Content", fontsize=11)
        page.insert_text((72 + fitz.get_text_length("Content", fontsize=11), 101), "2", fontsize=7)
        page.insert_text((72, 150), "Content2", fontsize=11)
        pdf.save(path)
        pdf.close()
        extracted = extract_text_with_coordinates(str(path), detect_graphics=False)
        numeric_words = [span for span in extracted.spans if span.text == "Content2"]
        assert len(numeric_words) == 2, [span.text for span in extracted.spans]
        assert [span.has_superscript_suffix for span in numeric_words] == [True, False]


def test_technical_terms_footnotes_and_private_headers_survive_conflicts_in_both_modes() -> None:
    import shutil
    import pymupdf
    import yaml
    from unittest.mock import patch

    class ClientStub:
        deployment_name = "technical-context-test"
        api_version = "offline-test"

        def reset_usage(self):
            pass

        def usage_snapshot(self):
            return {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                    "api_calls": 0, "missing_usage_responses": 0}

        def call_with_retries(self, *_args):
            raise AssertionError("Source-backed protection must not need another LLM verdict")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = root / "configs"
        config.mkdir()
        for name in ("policy.yaml", "rules.yaml"):
            shutil.copy2(ROOT / "configs" / name, config / name)
        settings = yaml.safe_load((ROOT / "configs/settings.yaml").read_text(encoding="utf-8"))
        settings["detection"].update(semantic_identity_enabled=False, ocr_identity_images=False,
                                     visual_identity_enabled=False)
        settings["safety"]["autonomous_repair_max_attempts"] = 0
        settings["paths"] = {key: str(root / key) for key in settings["paths"]}
        settings["paths"]["llm_costing_csv"] = str(root / "usage.csv")
        (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        source = root / "source.pdf"
        with pymupdf.open() as pdf:
            for _ in range(2):
                page = pdf.new_page(width=612, height=792)
                page.insert_text((72, 40), "March 19, 2021")
                page.insert_text((72, 180), "Earthwork related to utility installation, see Section 31 23 33.\n"
                                 "Trenching and Backfilling.")
                page.insert_text((72, 225), "Geotechnical Report: Prepared by Acme Engineering LLC")
                page.insert_text((72, 255), "Section 19, Earthwork.")
                page.insert_text((72, 285), "Maintenance Period for Trees, Shrubs, Groundcover and Plants.")
                page.insert_text((555, 320), "Moisture\nContent", fontsize=11)
                page.insert_text((555 + pymupdf.get_text_length("Content", fontsize=11), 331.125),
                                 "2", fontsize=7)
                page.insert_text((72, 390), "Manufacturer: Content2")
                page.insert_text((72, 420), "Inspection requirements apply.")
                page.insert_text((72, 720), "314 Cedar Avenue, San Carlos, CA 94070")
                page.insert_text((72, 750), "314 Cedar")
            pdf.save(source)
        with patch("spec_redaction.pipeline.LLMClient", return_value=ClientStub()):
            pipeline = RedactionPipeline(str(config))
        for term in ("Earthwork", "Trenching", "Geotechnical Report", "Groundcover"):
            pipeline.pseudonymizer.get_pseudonym(term, EntityType.ROLE_NAME_COMBOS)
        historical = dict(pipeline.pseudonymizer.forward_map)

        def detection(document):
            rules = RuleDetector(str(config / "rules.yaml")).detect(document)
            findings = [finding for finding in rules if finding.entity_type in {
                EntityType.SITE_ADDRESS, EntityType.MAILING_ADDRESS, EntityType.HEADERS_FOOTERS,
                EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            }]
            for term, entity_type, action in (
                ("Earthwork", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
                ("Earthwork.", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
                ("Trenching", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
                ("Geotechnical Report:", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
                ("Groundcover", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
                ("Content2", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE),
                ("Acme Engineering LLC", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE),
                ("March 19, 2021", EntityType.REVISION_DATES, ActionType.REMOVE),
                ("Inspection", EntityType.NAMED_SUPPLIER, ActionType.REMOVE),
            ):
                occurrences = []
                words = term.split()
                for index, span in enumerate(document.spans):
                    group = document.spans[index:index + len(words)]
                    if [word.text for word in group] != words:
                        continue
                    occurrences.append(group)
                assert occurrences, term
                finding = Finding(
                    entity_text=term, entity_type=entity_type, source=DetectionSource.LLM,
                    confidence=0.99, llm_confidence="high", llm_action=action,
                    spans=[span for group in occurrences for span in group], occurrences=occurrences,
                    evidence={"lexicon_source": "human"} if term == "Inspection" else {},
                    learned_action=ActionType.REMOVE if term == "Inspection" else None,
                )
                findings.append(finding)
                if term in {"Earthwork", "Earthwork.", "Trenching", "Geotechnical Report:", "Groundcover"}:
                    findings.append(finding.model_copy(update={
                        "entity_type": EntityType.MATERIALS_PRODUCTS, "llm_action": ActionType.KEEP,
                    }))
            return {"success": True, "findings": findings, "profile": {}}

        pipeline._run_detection = detection
        for style in ("normal", "blackout"):
            output = root / f"{style}.pdf"
            result = pipeline.process_document(str(source), str(output), mode="autonomous",
                                               redaction_style="blackout" if style == "blackout" else None)
            assert result["success"], result.get("errors")
            assert result["stages"]["verification"]["success"], result["stages"]["verification"]
            with pymupdf.open(output) as pdf:
                for page in pdf:
                    text = page.get_text()
                    for safe in ("Earthwork", "Trenching", "Geotechnical Report:", "Groundcover", "Moisture", "Content2", "Section 19"):
                        assert safe in text, (style, safe, text)
                    for private in ("Acme Engineering LLC", "March 19, 2021", "Inspection", "314 Cedar", "San Carlos"):
                        assert private not in text, (style, private, text)
                    assert "Manufacturer: Content2" not in text
            assert all(pipeline.pseudonymizer.forward_map[key] == value for key, value in historical.items())
            mapping_path = Path(settings["paths"]["intermediate_dir"]) / "pseudonym_mapping.json"
            if style == "normal":
                mapping_before = mapping_path.read_bytes()
            else:
                assert mapping_path.read_bytes() == mapping_before


def test_actual_bi_generic_typos_survive_conflicts_and_stale_state_in_both_modes() -> None:
    import json
    import shutil
    import pymupdf
    import yaml
    from unittest import SkipTest
    from unittest.mock import patch

    specification = ROOT / "data/input/BI-B2_60%DD_Spec-Book_20230526_part1.pdf"
    if not specification.exists():
        raise SkipTest("Optional real BI specification PDF is not present")

    class ClientStub:
        deployment_name = "generic-context-test"
        api_version = "offline-test"

        def reset_usage(self):
            pass

        def usage_snapshot(self):
            return {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                    "api_calls": 0, "missing_usage_responses": 0}

        def call_with_retries(self, *_args):
            raise AssertionError("This regression must not rely on another LLM verdict")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config = root / "configs"
        config.mkdir()
        for name in ("policy.yaml", "rules.yaml"):
            shutil.copy2(ROOT / "configs" / name, config / name)
        settings = yaml.safe_load((ROOT / "configs/settings.yaml").read_text(encoding="utf-8"))
        settings["detection"].update(semantic_identity_enabled=False, ocr_identity_images=False, visual_identity_enabled=False)
        settings["safety"]["autonomous_repair_max_attempts"] = 0
        settings["paths"] = {key: str(root / key) for key in settings["paths"]}
        settings["paths"]["llm_costing_csv"] = str(root / "usage.csv")
        (config / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        source = root / "source.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=10, to_page=10)
            source_words = [word[4] for word in pdf[0].get_text("words")]
            page = pdf.new_page()
            page.insert_text((72, 160), "Acme Utilities LLC")
            pdf.save(source)
        with patch("spec_redaction.pipeline.LLMClient", return_value=ClientStub()):
            pipeline = RedactionPipeline(str(config))
        for term in ("Mechancial", "Utiliites"):
            pipeline.pseudonymizer.get_pseudonym(term, EntityType.ROLE_NAME_COMBOS)
        historical = dict(pipeline.pseudonymizer.forward_map)

        def detection(document):
            findings = []
            for term in ("Mechancial", "Utiliites"):
                spans = [span for span in document.spans if span.text == term]
                assert len(spans) == 1
                finding = Finding(
                    entity_text=term, entity_type=EntityType.ROLE_NAME_COMBOS,
                    source=DetectionSource.LLM, confidence=0.99, llm_confidence="high",
                    llm_action=ActionType.REMOVE, entity_id=f"wrong_profile_{term}",
                    spans=spans, occurrences=[spans],
                )
                findings.extend([finding, finding.model_copy(update={
                    "entity_type": EntityType.MATERIALS_PRODUCTS, "entity_id": None,
                    "llm_action": ActionType.KEEP,
                })])
            spans = [span for span in document.spans if span.page_number == 2]
            findings.append(Finding(
                entity_text="Acme Utilities LLC", entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.LLM, confidence=0.99, llm_confidence="high",
                llm_action=ActionType.PSEUDONYMIZE, spans=spans, occurrences=[spans],
            ))
            return {"success": True, "findings": findings, "profile": {}}

        pipeline._run_detection = detection
        for style in ("normal", "blackout"):
            output = root / f"{style}.pdf"
            result = pipeline.process_document(
                str(source), str(output), mode="autonomous",
                redaction_style="blackout" if style == "blackout" else None,
            )
            assert result["success"], result.get("errors")
            assert result["stages"]["verification"]["success"], result["stages"]["verification"]
            with pymupdf.open(output) as pdf:
                assert [word[4] for word in pdf[0].get_text("words")] == source_words
                assert "Acme Utilities LLC" not in pdf[1].get_text()
            assert all(pipeline.pseudonymizer.forward_map[key] == value for key, value in historical.items())
            assert len(pipeline.pseudonymizer.forward_map) == len(historical) + 1
            mapping_path = Path(settings["paths"]["intermediate_dir"]) / "pseudonym_mapping.json"
            if style == "normal":
                mapping_before = mapping_path.read_bytes()
            else:
                assert mapping_path.read_bytes() == mapping_before


def test_generic_technical_guard_respects_compound_names_logos_and_human_decisions() -> None:
    document = _document(
        "Provide equipment by Green Engineering for coordination.\n"
        "Jane Inspection coordinates electrical systems.\n"
        "Mechanical Systems\n"
        "Inspection requirements apply.\n"
        "Unrelated installation requirements are safe.\n"
        "National Coordination\n"
        "Coordination\n"
    )
    findings = []
    for line_number, value, entity_type in (
        (0, "Green Engineering", EntityType.NAMED_SUPPLIER),
        (1, "Jane Inspection", EntityType.ROLE_NAME_COMBOS),
        (2, "Mechanical Systems", EntityType.ARCHITECT_FIRM_NAME),
        (3, "Inspection", EntityType.NAMED_SUPPLIER),
        (5, "National Coordination", EntityType.NAMED_SUPPLIER),
        (6, "Coordination", EntityType.NAMED_SUPPLIER),
    ):
        spans = [span for span in document.spans if span.block_number == line_number]
        tokens = value.split()
        spans = [span for span in spans if span.text in tokens]
        if line_number == 2:
            for span in spans:
                span.is_ocr = True
        findings.append(Finding(
            entity_text=value, entity_type=entity_type, source=DetectionSource.RULE,
            confidence=0.99, learned_action=ActionType.REMOVE, spans=spans, occurrences=[spans],
            evidence={"lexicon": True, "lexicon_source": "human"} if line_number == 3 else {},
        ))
    guarded = PolicyEngine.preserve_generic_technical_usage(findings, document)
    policy = PolicyEngine()
    assert {finding.entity_text for finding in guarded} == {finding.entity_text for finding in findings}
    assert all(policy.get_action_for_finding(finding) == ActionType.REMOVE for finding in guarded)
    assert not any(finding.evidence.get("protected_generic_usage") for finding in guarded)


def test_logo_expansion_rejects_real_text_and_ambiguous_symbol_layouts() -> None:
    import pymupdf

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.models.document import ImageWord

    image = [375, 620, 544, 675]
    name = [434, 623, 539, 672]
    symbol = [376, 622, 427, 673]
    cases = (
        (True, [("(", symbol)]),
        (True, [("Gi)", symbol), ("ill", [390, 638, 412, 672])]),
        (False, [("RFI", symbol)]),
        (False, [("ill", symbol)]),
        (False, [("90%", symbol)]),
        (False, [("NOTE:", symbol)]),
        (False, [("(", symbol), ("Approved", [375, 620, 410, 630])]),
        (False, [("(", [436, 623, 470, 672])]),
        (False, [("(", [376, 650, 427, 660])]),
        (False, [("(", symbol), ("(", symbol), ("(", symbol), ("(", symbol)]),
    )
    for expected, unused in cases:
        span = Span(
            text="Stantec", start_char=0, end_char=7, page_number=1, bbox=name,
            is_ocr=True, image_bbox=image, image_word_count=1 + len(unused),
            image_words=[ImageWord(text="Stantec", bbox=name)] + [
                ImageWord(text=text, bbox=bbox) for text, bbox in unused
            ],
        )
        span = Span.model_validate(span.model_dump(mode="json"))
        cluster = EntityCluster(
            cluster_id="stantec", canonical_text="Stantec", entity_type=EntityType.ARCHITECT_FIRM_NAME,
            confidence=0.99, proposed_action=ActionType.PSEUDONYMIZE, total_occurrences=1,
            spans=[span], occurrences=[[span]], pages=[1], variants=["Stantec"],
        )
        redactor = Redactor()
        plan, skipped = redactor._build_plan([cluster], {
            cluster.cluster_id: {"cluster_id": cluster.cluster_id, "action": "remove"},
        }, 1)
        assert not skipped
        rect = redactor._complete_logo_rect(redactor._group_plan(plan)[0], plan, pymupdf.Rect(0, 0, 612, 792))
        assert (rect is not None) == expected, unused


def test_reported_bi_cover_removes_logo_symbols_despite_ocr_artifacts() -> None:
    from collections import Counter
    import pymupdf
    from unittest import SkipTest
    from unittest.mock import patch

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.verify.verifier import Verifier

    specification = ROOT / "data/input/BI-B2_60%DD_Spec-Book_20230526_part1.pdf"
    if not specification.exists():
        raise SkipTest("Optional real BI specification PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "bi-cover.pdf"
        with pymupdf.open(specification) as original, pymupdf.open() as pdf:
            pdf.insert_pdf(original, from_page=0, to_page=0)
            native_words = Counter(word[4] for word in pdf[0].get_text("words"))
            reference = pdf[0].get_pixmap(clip=pymupdf.Rect(60, 315, 550, 337)).samples
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        clusters = []
        for name, entity_type, tokens in (
            ("Boehringer Ingelheim", EntityType.OWNER_CLIENT_NAME, {"boehringer", "ingelheim"}),
            ("Stantec", EntityType.ARCHITECT_FIRM_NAME, {"stantec"}),
        ):
            spans = [span for span in document.spans if span.is_ocr and span.text.casefold() in tokens]
            assert {span.text.casefold() for span in spans} == tokens
            clusters.append(EntityCluster(
                cluster_id=name, canonical_text=name, entity_type=entity_type,
                confidence=0.99, proposed_action=ActionType.PSEUDONYMIZE,
                total_occurrences=1, spans=spans, occurrences=[spans], pages=[1], variants=[name],
            ))
        for action in ("pseudonymize", "generalize", "remove"):
            decisions = [{"cluster_id": cluster.cluster_id, "action": action, "pseudonym": f"ORG_{index}"}
                         for index, cluster in enumerate(clusters, 1)]
            with pymupdf.open(source) as pdf:
                redactor = Redactor()
                plan, skipped = redactor._build_plan(
                    clusters, {decision["cluster_id"]: decision for decision in decisions}, len(pdf),
                )
                assert not skipped
                assert all(redactor._complete_logo_rect(group, plan, pdf[0].rect) is not None
                           for group in redactor._group_plan(plan))
            with patch.object(pymupdf.Page, "get_textpage_ocr", lambda page, **kwargs: page.get_textpage()):
                retained = Verifier().verify_occurrences(str(source), clusters, decisions)
            assert len(retained) == 2 and all("logo image pixels" in issue for issue in retained), retained
            output = Path(directory) / f"{action}.pdf"
            result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), clusters, decisions)
            assert result["success"], result
            assert result["coverage"]["complete"]
            assert Verifier().verify_occurrences(str(output), clusters, decisions) == []
            with pymupdf.open(output) as pdf:
                page = pdf[0]
                expected = native_words.copy()
                actual = Counter(word[4] for word in page.get_text("words"))
                assert actual == expected, (expected - actual, actual - expected)
                for cluster in clusters:
                    rect = pymupdf.Rect(cluster.spans[0].image_bbox) + (1, 1, -1, -1)
                    assert max(page.get_pixmap(clip=rect).samples) == 0
                assert page.get_pixmap(clip=pymupdf.Rect(60, 315, 550, 337)).samples == reference
                for image in page.get_images(full=True):
                    assert all(value >= 250 for value in pymupdf.Pixmap(pdf, image[0]).samples)


def test_reported_permit_pages_preserve_blank_labels_and_remove_gensler_logo() -> None:
    from collections import Counter
    import pymupdf
    from unittest import SkipTest

    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.detection.propagator import AliasPropagator
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.verify.verifier import Verifier

    permit = ROOT / "data/input/2024-0308_Project Manual_Permit.pdf"
    if not permit.exists():
        raise SkipTest("Optional real permit PDF is not present")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "reported-pages.pdf"
        with pymupdf.open(permit) as original, pymupdf.open() as pdf:
            for _ in range(3):
                pdf.new_page()
            for page_index in (12, 18):
                pdf.insert_pdf(original, from_page=page_index, to_page=page_index)
            native_words = {index: Counter(word[4] for word in pdf[index].get_text("words"))
                            for index in (3, 4)}
            heading = pymupdf.Rect(21.9, 25.2, 239.4, 61.2)
            heading_pixels = pdf[4].get_pixmap(clip=heading).samples
            pdf.save(source)
        document = extract_text_with_coordinates(str(source), ocr_identity_images=True)
        logos = [span for span in document.spans if span.text.casefold() == "gensler"]
        assert {span.page_number for span in logos} == {4, 5}
        assert len([span for span in logos if span.is_ocr]) == 1
        findings = AliasPropagator().propagate(document, {"entities": [{
            "canonical": "Gensler", "entity_type": "architect_firm_name", "aliases": [],
        }]})
        for label, page_number in (("E-Mail", 4), ("RFI", 5)):
            partial = [span for span in document.spans
                       if span.text == label and span.page_number == page_number]
            assert len(partial) == 1
            first = partial[0]
            full = [span for span in document.spans if span.page_number == page_number
                    and span.block_number == first.block_number and span.line_number == first.line_number]
            for spans in (partial, full):
                findings.append(Finding(
                    entity_text=" ".join(span.text for span in spans),
                    entity_type=EntityType.NAMED_SUPPLIER, source=DetectionSource.LLM,
                    confidence=0.99, learned_action="remove", spans=spans, occurrences=[spans],
                ))
        findings = PolicyEngine.preserve_form_labels(findings, document)
        assert all(finding.entity_text.casefold() == "gensler" for finding in findings), findings
        cluster = EntityCluster(
            cluster_id="gensler", canonical_text="Gensler", variants=["Gensler"],
            entity_type=EntityType.ARCHITECT_FIRM_NAME, confidence=0.99,
            proposed_action=ActionType.PSEUDONYMIZE, total_occurrences=len(logos),
            pages=[4, 5], spans=logos, occurrences=[[span] for span in logos],
        )
        for action in ("pseudonymize", "remove"):
            output = Path(directory) / f"{action}.pdf"
            decisions = [{"cluster_id": cluster.cluster_id, "action": action, "pseudonym": "ORG_457"}]
            result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), [cluster], decisions)
            assert result["success"], result
            assert Verifier().verify_occurrences(str(output), [cluster], decisions) == []
            with pymupdf.open(output) as pdf:
                assert "E-Mail Address:" in pdf[3].get_text()
                assert "RFI Number" in pdf[4].get_text()
                assert pdf[4].get_pixmap(clip=heading).samples == heading_pixels
                for page_index in (3, 4):
                    expected = native_words[page_index].copy()
                    expected.pop("Gensler", None)
                    actual = Counter(word[4] for word in pdf[page_index].get_text("words")
                                     if word[4] != "ORG_457")
                    assert actual == expected, (page_index, expected - actual, actual - expected)


def test_blank_form_labels_preserve_keywords_but_not_sensitive_values() -> None:
    document = _document("RFI Number: RFI-7291\nE-Mail Address: contact@example.com")
    findings = [Finding(
        entity_text="RFI Number: RFI-7291 E-Mail Address: contact@example.com",
        entity_type=EntityType.NAMED_SUPPLIER, source=DetectionSource.RULE,
        confidence=0.99, learned_action="remove", spans=document.spans,
        occurrences=[document.spans],
    )]
    for word in ("RFI", "E-Mail"):
        spans = [span for span in document.spans if span.text == word]
        assert len(spans) == 1
        findings.append(Finding(
            entity_text=word, entity_type=EntityType.NAMED_SUPPLIER,
            source=DetectionSource.LLM, confidence=0.99, learned_action="remove",
            spans=spans, occurrences=[spans],
        ))
    preserved = PolicyEngine.preserve_form_labels(findings, document)
    assert {finding.entity_text for finding in preserved} == {"RFI-7291", "contact@example.com"}
    assert all(span.text in {"RFI-7291", "contact@example.com"}
               for finding in preserved for span in finding.spans)


def test_generic_specification_labels_are_not_sensitive_targets() -> None:
    from spec_redaction.detection.profiler import DocumentProfiler
    from spec_redaction.llm.hardening import is_generic_party_phrase, is_generic_role_label
    from spec_redaction.models.finding import Finding
    from spec_redaction.models.enums import DetectionSource, EntityType
    from spec_redaction.policy.engine import PolicyEngine

    generic = (
        "Basis-of-Design", "Basis-of-Design Product", "Basis-",
        "The entity named as such in the Agreement",
        "BASIS-OF-DESIGN PRODUCT:", "Basis - of - Design Product",
        "Basis of Design", "The entity named as such in the Agreement.",
        "The entity named as such\nin the Agreement",
        "Basis\u2011of\u2011Design Product",
        "RFI Number", "RFI Number:", "Email address", "E-Mail Address:",
        "SUBCONTRACTORS AND", "List Subcontractors", "MAJOR MATERIAL SUPPLIERS LIST",
        "SUBCONTRACTORS AND MAJOR MATERIAL SUPPLIERS LIST", "File", "OFile",
    )
    identities = (
        "Basis Design Group LLC", "Basis-of-Design Product: US Gypsum",
        "Basis-Design Manufacturing Inc.", "The entity named as such in the Agreement: Harbor LLC",
        "RFI Number: RFI-7291", "E-Mail Address: contact@example.com",
        "Subcontractors and Acme Inc.", "List Subcontractors: Acme Inc.", "File Company LLC",
    )
    for text in generic:
        assert is_generic_role_label(text), text
        assert is_generic_party_phrase(text), text
    for text in identities:
        assert not is_generic_role_label(text), text
        assert not is_generic_party_phrase(text), text
    profile = DocumentProfiler._validate({"entities": [
        {"canonical": text, "entity_type": "named_supplier", "aliases": []}
        for text in generic + identities
    ]}, "\n".join(generic + identities))
    canonicals = {entity["canonical"] for entity in profile["entities"]}
    assert not canonicals.intersection(generic), canonicals
    assert "Basis Design Group LLC" in canonicals
    for source in (DetectionSource.RULE, DetectionSource.LLM):
        findings = [Finding(
            entity_text=text, entity_type=EntityType.NAMED_SUPPLIER, source=source,
            confidence=0.99, learned_action="remove", rule_auto_eligible=True,
        ) for text in generic + identities]
        result = PolicyEngine().combine_detections(
            findings if source == DetectionSource.RULE else [],
            findings if source == DetectionSource.LLM else [],
        )
        assert [finding.entity_text for finding in result] == list(identities)


def test_generic_party_labels_are_not_proper_names() -> None:
    from spec_redaction.llm.hardening import is_generic_party_phrase

    for label in [
        "Architect's Name", "Architect\u2019s Name:", "ARCHITECT NAME",
        "Manufacturer's", "MANUFACTURER", "The Manufacturer's",
        "Owner's Name", "Engineer Name", "Architect of Record",
        "Construction Manager", "Commissioning Agent",
    ]:
        assert is_generic_party_phrase(label), label
    for name in [
        "DGA", "Acme Manufacturing Inc.", "Architectural Products Inc.",
        "Manufacturer Acme", "Architect's Name: DGA",
    ]:
        assert not is_generic_party_phrase(name), name


def test_policy_rejects_sensitive_role_labels_but_retains_named_values() -> None:
    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.policy_engine = PolicyEngine(
        str(ROOT / "configs" / "policy.yaml"),
        str(ROOT / "configs" / "rules.yaml"),
        str(ROOT / "configs" / "settings.yaml"),
    )
    findings = []
    for source in [DetectionSource.LLM, DetectionSource.RULE]:
        for label, entity_type in [
            ("Architect's Name", EntityType.ARCHITECT_OF_RECORD_NAME),
            ("Manufacturer's", EntityType.NAMED_SUPPLIER),
            ("Owner's Name", EntityType.OWNER_CLIENT_NAME),
        ]:
            findings.append(Finding(
                entity_text=label,
                entity_type=entity_type,
                source=source,
                confidence=0.4,
                llm_action=ActionType.REMOVE,
                learned_action=ActionType.REMOVE if source == DetectionSource.RULE else None,
                spans=_document(label).spans,
            ))
    for name, entity_type in [
        ("DGA", EntityType.ARCHITECT_FIRM_NAME),
        ("Acme Manufacturing Inc.", EntityType.NAMED_SUPPLIER),
    ]:
        findings.append(Finding(
            entity_text=name,
            entity_type=entity_type,
            source=DetectionSource.RULE,
            confidence=0.99,
            spans=_document(name).spans,
        ))
    result = pipeline._run_policy_application(findings)
    assert result["success"], result
    assert {finding.entity_text for finding in result["combined_findings"]} == {
        "DGA", "Acme Manufacturing Inc.",
    }


def test_unlabeled_title_page_address_with_full_state_name() -> None:
    document = _document(
        "ATC BUILDING C\nPROJECT MANUAL\n"
        "10075 BARNES CANYON RD\nSAN DIEGO, CALIFORNIA 92121\n"
        "END OF SECTION"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    address_words = {
        span.text for finding in findings
        if finding.entity_type == EntityType.SITE_ADDRESS
        for span in finding.spans
    }
    assert {"10075", "BARNES", "CANYON", "RD", "SAN", "DIEGO,", "CALIFORNIA", "92121"} <= address_words
    assert "SECTION" not in address_words


def test_project_header_is_detected_across_vertical_positions() -> None:
    document = _document("\n".join(["ATC Bldg C - Level 5 TI"] * 3))
    document.page_count = 3
    document.page_heights = [792.0] * 3
    for span in document.spans:
        span.page_number = span.block_number + 1
        top = 36.0 if span.page_number < 3 else 45.0
        span.bbox = [36.0, top, 180.0, top + 8.0]
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(document)
    project_findings = [
        finding for finding in findings
        if finding.entity_type in {
            EntityType.PROJECT_NAME,
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
        }
        and "ATC" in finding.entity_text
    ]
    assert {span.page_number for finding in project_findings for span in finding.spans} == {1, 2, 3}


def test_project_identity_redactions_pass_full_release_gate() -> None:
    import pymupdf

    from spec_redaction.apply.metadata_scrub import MetadataScrubber
    from spec_redaction.apply.redactor import Redactor
    from spec_redaction.clustering.clusterer import EntityClusterer
    from spec_redaction.ingestion.extractor import extract_text_with_coordinates
    from spec_redaction.pseudonymize.mapper import Pseudonymizer
    from spec_redaction.review.queue import ReviewQueue
    from spec_redaction.verify.verifier import Verifier

    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.pdf"
        output = Path(directory) / "output.pdf"
        with pymupdf.open() as pdf:
            for index in range(3):
                page = pdf.new_page()
                page.insert_text((36, 36 + index * 6), "ATC Bldg C - Level 5 TI")
                page.insert_text((72, 180), "ASTM C 840: Technical requirements remain.")
                page.insert_text((72, 220), "Less than 2% of ceiling tiles are out of place.")
                page.insert_text((72, 240), "Less than 2% of lamps are not working.")
                page.insert_text((72, 260), "Maximum moisture content: 12.5%.")
                if index == 0:
                    page.insert_text((72, 400), "10075 BARNES CANYON RD")
                    page.insert_text((72, 420), "SAN DIEGO, CALIFORNIA 92121")
                if index == 1:
                    page.insert_text((72, 100), "B. Owner's Name: Alexandria Real Estate Equities.")
                    page.insert_text((72, 120), "C. Architect's Name: DGA.")
                if index == 2:
                    page.insert_text((72, 100), "Manufacturer's instructions and field reports.")
                    page.insert_text((72, 140), "Acme Manufacturing Inc.")
            pdf.save(source)

        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.config_dir = str(ROOT / "configs")
        pipeline._load_configurations()
        pipeline.settings_config["detection"]["visual_identity_enabled"] = False
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.policy_engine = PolicyEngine(
            str(ROOT / "configs" / "policy.yaml"),
            str(ROOT / "configs" / "rules.yaml"),
            str(ROOT / "configs" / "settings.yaml"),
        )
        pipeline.clusterer = EntityClusterer()
        mapping_path = Path(directory) / "mapping.json"
        mapping_path.write_text("", encoding="utf-8")
        pipeline.pseudonymizer = Pseudonymizer(mapping_file_path=str(mapping_path))
        pipeline.review_queue = ReviewQueue(pipeline.policy_engine)
        pipeline.redactor = Redactor(pipeline.pseudonymizer)
        pipeline.metadata_scrubber = MetadataScrubber()
        pipeline.verifier = Verifier()
        document = extract_text_with_coordinates(str(source))
        findings = pipeline.rule_detector.detect(document)
        full_text = pipeline.rule_detector._get_full_text(document)
        for value, entity_type, action in [
            ("Architect's Name", EntityType.ARCHITECT_OF_RECORD_NAME, ActionType.REMOVE),
            ("Manufacturer's", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE),
            ("Acme Manufacturing Inc.", EntityType.NAMED_SUPPLIER, ActionType.PSEUDONYMIZE),
        ]:
            start = full_text.index(value)
            spans = pipeline.rule_detector._find_spans_for_text_range(
                document, start, start + len(value)
            )
            findings.append(Finding(
                entity_text=value,
                entity_type=entity_type,
                source=DetectionSource.LLM,
                confidence=0.9 if value.startswith("Acme") else 0.4,
                llm_action=action,
                spans=spans,
                occurrences=[spans],
            ))
        policy = pipeline._run_policy_application(findings)
        assert policy["success"], policy
        clustered = pipeline._run_clustering(policy["combined_findings"])
        assert clustered["success"], clustered
        clusters = clustered["clusters"]
        reviewed = pipeline._run_review_and_decision(clusters, "autonomous", False)
        assert reviewed["success"], reviewed
        decisions = reviewed["decisions"]
        applied = pipeline._run_application(str(source), str(output), clusters, decisions)
        assert applied["success"], applied
        verified = pipeline._run_verification(str(source), str(output), clusters, decisions, applied)
        assert verified["success"], verified["issues"]
        with pymupdf.open(output) as pdf:
            text = " ".join(page.get_text() for page in pdf)
        for value in ["Alexandria", "10075", "92121", "ATC", "DGA", "Acme"]:
            assert value not in text
        assert text.count("Technical requirements remain.") == 3
        assert text.count("2%") == 6
        assert text.count("12.5%") == 3
        assert "Architect's Name:" in text
        assert "Manufacturer's instructions and field reports." in text


def test_dates_and_phone_numbers_use_contextual_rules() -> None:
    text = (
        "Revision Date: 01/02/2025\n"
        "Concrete tested on 01/02/2025\n"
        "Phone: 212-555-1212\n"
        "Part #123-456-7890"
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml")).detect(
        _document(text)
    )
    dates = [
        finding for finding in findings
        if finding.entity_type == EntityType.REVISION_DATES
    ]
    phones = [
        finding for finding in findings
        if finding.entity_type == EntityType.PHONE_NUMBER
    ]
    assert len(dates) == 1 and dates[0].entity_text == "01/02/2025"
    assert any("212-555-1212" in finding.entity_text for finding in phones)
    assert not any("123-456-7890" in finding.entity_text for finding in phones)


def test_technical_percentages_are_not_financial_redaction_targets() -> None:
    text = (
        "Less than 2% of ceiling tiles are out of place.\n"
        "Less than 2% of lamps are not working.\n"
        "Maximum moisture content: 12.5%.\n"
        "Provide 100% coverage and allow 150% elongation.\n"
        "Standard retainage: 5%.\n"
        "Contract amount: $2,500.\n"
        "Confidential negotiated contractor fee: 12.5%."
    )
    findings = RuleDetector(str(ROOT / "configs" / "rules.yaml"))._detect_regex(
        _document(text)
    )
    financial = [
        finding for finding in findings
        if finding.entity_type == EntityType.DOLLAR_AMOUNTS
    ]
    percentages = [finding for finding in financial if "%" in finding.entity_text]
    assert len(percentages) == 1, [(finding.entity_text, finding.context_snippet) for finding in percentages]
    assert percentages[0].entity_text == "12.5%"
    assert percentages[0].evidence.get("route") == "verify"
    assert any(finding.entity_text == "$2,500.00" or finding.entity_text == "$2,500" for finding in financial)


def test_confirmed_decisions_feed_probationary_lexicon() -> None:
    text = "Acme Construction LLC"
    document = _document(text)
    cluster = EntityCluster(
        cluster_id="supplier-1",
        canonical_text=text,
        variants=[text, "ACME"],
        entity_type=EntityType.NAMED_SUPPLIER,
        total_occurrences=1,
        pages=[1],
        proposed_action=ActionType.PSEUDONYMIZE,
        confidence=0.9,
    )
    with TemporaryDirectory() as directory:
        pipeline = RedactionPipeline.__new__(RedactionPipeline)
        pipeline.rule_detector = RuleDetector(str(ROOT / "configs" / "rules.yaml"))
        pipeline.settings_config = {"detection": {}}
        pipeline.learned_lexicon = LearnedLexicon(
            Path(directory) / "learned.jsonl"
        )
        pipeline._learn_confirmed_decisions(
            document,
            [cluster],
            [{
                "cluster_id": "supplier-1",
                "action": "pseudonymize",
                "decision_maker": "human",
            }],
            document_id="confirmed.pdf",
        )
        active = pipeline.learned_lexicon.active_entries()
        assert len(active) == 1 and active[0]["source"] == "human"
        assert "ACME" in active[0]["aliases"]


def test_lexicon_checkpoints_decisions_before_failed_or_interrupted_output() -> None:
    import csv
    from unittest.mock import Mock, patch

    for outcome in ("completed", "failed", "quarantined", "interrupted"):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            text = "Acme Construction LLC"
            document = _document(text + " (ACME)\nSafe technical requirement")
            supplier_spans = [span for span in document.spans if span.end_char <= len(text)]
            finding = Finding(
                entity_text=text, entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.LLM, confidence=0.9, spans=supplier_spans,
                llm_action=ActionType.PSEUDONYMIZE,
            )
            cluster = EntityCluster(
                cluster_id="supplier", canonical_text=text, variants=[text, "ACME"],
                entity_type=EntityType.NAMED_SUPPLIER, confidence=0.9,
                proposed_action=ActionType.PSEUDONYMIZE, spans=supplier_spans,
                total_occurrences=1, pages=[1], sources=[DetectionSource.LLM],
            )
            decisions = [{
                "cluster_id": "supplier", "action": "pseudonymize",
                "decision_maker": "llm_autonomous",
            }]
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {
                "detection": {"rule_first_enabled": True},
                "paths": {"reports_dir": str(root / "reports")},
            }
            pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
            pipeline.policy_engine = PolicyEngine()
            path = root / "learned.jsonl"
            pipeline.learned_lexicon = LearnedLexicon(path)
            pipeline._begin_usage_tracking = Mock(side_effect=[
                {"run_id": "run-0"}, {"run_id": "run-1"},
            ])
            pipeline._finish_usage_tracking = Mock()
            pipeline._run_preflight = Mock(return_value={"success": True})
            pipeline._run_ingestion = Mock(return_value={"success": True, "document": document})
            pipeline._run_detection = Mock(return_value={
                "success": True, "findings": [finding],
                "considered_but_kept": [{
                    "entity_text": "Safe technical requirement",
                    "entity_type": "execution_requirements", "confidence": "high",
                }],
            })
            pipeline._run_policy_application = Mock(return_value={
                "success": True, "combined_findings": [finding],
            })
            pipeline._run_clustering = Mock(return_value={"success": True, "clusters": [cluster]})
            pipeline._run_review_and_decision = Mock(return_value={
                "success": True, "decisions": decisions,
            })
            pipeline._output_signature = Mock(return_value=None)
            pipeline._quarantine_output = Mock(return_value=(
                str(root / "quarantine.pdf") if outcome == "quarantined" else None
            ))

            def application(*_args):
                saved = LearnedLexicon(path).entries
                assert {entry["text"] for entry in saved} == {
                    text, "Safe technical requirement",
                }, (outcome, saved)
                with Path(pipeline._candidate_csv_results["candidate_csv_path"]).open(encoding="utf-8-sig", newline="") as handle:
                    candidates = list(csv.DictReader(handle))
                assert {row["entity_text"] for row in candidates} == {text, "Safe technical requirement"}
                supplier = next(row for row in candidates if row["entity_text"] == text)
                assert supplier["final_action"] == "pseudonymize"
                assert supplier["run_status"] == "in_progress"
                if outcome == "interrupted":
                    raise KeyboardInterrupt()
                return {"success": outcome != "failed"}

            pipeline._run_application = Mock(side_effect=application)
            pipeline._run_verification = Mock(return_value={
                "success": outcome == "completed", "issues": ["Unresolved output"],
            })
            pipeline._run_autonomous_repair = Mock(return_value={
                "clusters": [cluster], "decisions": decisions,
                "application": {"success": outcome != "failed"},
                "verification": {"success": False, "issues": ["Unresolved output"]},
                "attempts": [],
            })
            for _attempt in range(2):
                try:
                    with patch("spec_redaction.pipeline.prepare_release_report", return_value=str(root / "release.json")):
                        result = pipeline.process_document(
                            str(root / "source.pdf"), str(root / "output.pdf"), mode="autonomous",
                        )
                except KeyboardInterrupt:
                    assert outcome == "interrupted"
                else:
                    assert outcome != "interrupted"
                    assert result["success"] == (outcome == "completed"), result
                    assert result["candidate_csv_path"].endswith(f"source_candidates_run-{_attempt}.csv")
                saved = LearnedLexicon(path).entries
                assert len(saved) == 2, (outcome, saved)
                assert all(entry["source"] == "llm" and entry["support"] == 1 for entry in saved)
                with Path(pipeline._candidate_csv_results["candidate_csv_path"]).open(encoding="utf-8-sig", newline="") as handle:
                    candidates = list(csv.DictReader(handle))
                assert len(candidates) == 2
                assert all(row["run_status"] == outcome for row in candidates)
                assert all(row["run_id"] == f"run-{_attempt}" for row in candidates)
            assert pipeline._finish_usage_tracking.call_count == 2
            assert len(list((root / "reports" / "candidates").glob("source_candidates_*.csv"))) == 2


def test_lexicon_checkpoint_repairs_only_its_own_unconfirmed_decision() -> None:
    with TemporaryDirectory() as directory:
        lexicon = LearnedLexicon(Path(directory) / "learned.jsonl")
        details = {
            "source": "llm", "document_text": "Acme LLC",
            "document_id": "same.pdf", "scope": "global", "run_id": "current-run",
        }
        assert lexicon.record_decision("Acme LLC", "named_supplier", "remove", **details)
        assert lexicon.record_decision("Acme LLC", "named_supplier", "pseudonymize", **details)
        entry = lexicon.entries[0]
        assert entry["action"] == "pseudonymize" and entry["support"] == 1
        assert not lexicon.record_decision(
            "Acme LLC", "named_supplier", "remove", **{**details, "run_id": "another-run"},
        )
        assert lexicon.record_decision(
            "Acme LLC", "named_supplier", "pseudonymize", **{**details, "document_id": "another.pdf"},
        )
        assert not lexicon.record_decision("Acme LLC", "named_supplier", "remove", **details)
        assert lexicon.entries[0]["support"] == 2
        assert lexicon.record_decision(
            "Acme LLC", "named_supplier", "keep", **{**details, "source": "human"},
        )
        assert not lexicon.record_decision("Acme LLC", "named_supplier", "remove", **details)
        assert lexicon.entries[0]["action"] == "keep"
        assert lexicon.entries[0]["source"] == "human"


def test_lexicon_checkpoints_completed_candidate_batches_before_later_failure() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import Mock
    from spec_redaction.detection.llm_detector import LLMDetector

    for interrupted in (False, True):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "learned.jsonl"
            candidate_names = [f"Supplier{index} Inc" for index in range(12)]
            candidate_names[5] = "Installer Qualifications"
            document = _document("\n".join(candidate_names))
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {"detection": {"rule_first_enabled": True}}
            pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
            pipeline.policy_engine = PolicyEngine()
            pipeline.learned_lexicon = LearnedLexicon(path)
            pipeline._active_usage_record = {"run_id": "batch-test"}
            pipeline._lexicon_document_id = "source.pdf"
            candidates = [Finding(
                entity_text=candidate_names[index], entity_type=EntityType.NAMED_SUPPLIER,
                source=DetectionSource.RULE, confidence=0.5,
                spans=document.spans[index * 2:index * 2 + 2],
            ) for index in range(12)]
            candidates[9].spans = [span.model_copy(update={
                "image_kind": "professional_seal", "image_bbox": span.bbox,
            }) for span in candidates[9].spans]
            response = {"decisions": [{
                "candidate_id": index, "decision": "sensitive",
                "entity_type": "named_supplier", "action": "pseudonymize",
                "confidence": "high", "reason": "Named supplier",
            } for index in range(10) if index != 7]}
            response["decisions"][5].update(
                decision="keep", entity_type="materials_products", action="keep",
            )
            response["decisions"][6].update(decision="uncertain", action="flag")
            response["decisions"][7].update(confidence="medium")

            def later_batch(*_args):
                saved = LearnedLexicon(path).entries
                assert {entry["text"] for entry in saved} == set(candidate_names[:6])
                assert all(entry["source"] == "llm" and entry["support"] == 1 for entry in saved)
                if interrupted:
                    raise KeyboardInterrupt()
                return None

            client = SimpleNamespace(
                deployment_name="offline", call_with_retries=Mock(),
            )
            client.call_with_retries.side_effect = lambda *_args: (
                response if client.call_with_retries.call_count == 1 else later_batch()
            )
            detector = LLMDetector(
                client, pipeline.policy_engine.policy_config,
                cache_dir=str(Path(directory) / "cache"), cache_enabled=False,
            )
            detector.progress_callback = lambda findings, kept: pipeline._checkpoint_detected_decisions(
                document, findings, kept,
            )
            try:
                detector.verify_candidates(candidates)
            except KeyboardInterrupt:
                assert interrupted
            else:
                assert not interrupted and detector.failures
            requested_ids = [[item["candidate_id"] for item in json.JSONDecoder().raw_decode(
                call.args[0].split("Candidates:\n", 1)[1],
            )[0]] for call in client.call_with_retries.call_args_list]
            expected_ids = [list(range(10)), [7]]
            if not interrupted:
                expected_ids.append([10, 11])
                assert {candidate_id for failure in detector.failures for candidate_id in failure["candidate_ids"]} == {7, 10, 11}
            assert requested_ids == expected_ids
            assert len(LearnedLexicon(path).entries) == 6


def test_lexicon_checkpoints_hitl_decisions_before_failed_finalization() -> None:
    import csv
    from unittest.mock import Mock
    from spec_redaction.review.session import ReviewSession

    for outcome in ("failed", "interrupted", "incomplete"):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            document = _document("Acme LLC")
            cluster = EntityCluster(
                cluster_id="supplier", canonical_text="Acme LLC", variants=["Acme LLC"],
                entity_type=EntityType.NAMED_SUPPLIER, confidence=0.9,
                proposed_action=ActionType.PSEUDONYMIZE, spans=document.spans,
                total_occurrences=1, pages=[1], review_tier="review",
            )
            session = ReviewSession.create(
                root / "session", input_path=str(root / "source.pdf"),
                output_path=str(root / "output.pdf"),
            )
            clusters = [cluster]
            if outcome == "incomplete":
                clusters.append(cluster.model_copy(update={"cluster_id": "unreviewed"}))
            session.save_clusters(clusters)
            session.save_decision("supplier", {
                "cluster_id": "supplier", "action": "remove", "decision_maker": "human",
            })
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {
                "detection": {"rule_first_enabled": True},
                "paths": {"reports_dir": str(root / "reports")},
            }
            pipeline.rule_detector = RuleDetector(str(ROOT / "configs/rules.yaml"))
            path = root / "learned.jsonl"
            pipeline.learned_lexicon = LearnedLexicon(path)
            pipeline._begin_usage_tracking = Mock(return_value={"run_id": "hitl-test"})
            pipeline._checkpoint_usage = Mock()
            pipeline._finish_usage_tracking = Mock()
            pipeline._run_ingestion = Mock(return_value={"success": True, "document": document})

            def application(*_args):
                saved = LearnedLexicon(path).entries
                assert len(saved) == 1 and saved[0]["action"] == "remove"
                assert saved[0]["source"] == "human"
                if outcome == "interrupted":
                    raise KeyboardInterrupt()
                return {"success": False, "error": "Expected application failure"}

            pipeline._run_application = Mock(side_effect=application)
            try:
                result = pipeline.finalize_session(str(session.directory))
            except KeyboardInterrupt:
                assert outcome == "interrupted"
            else:
                assert outcome != "interrupted" and not result["success"]
            saved = LearnedLexicon(path).entries
            assert len(saved) == 1 and saved[0]["source"] == "human" and saved[0]["support"] == 1
            with Path(pipeline._candidate_csv_results["candidate_csv_path"]).open(encoding="utf-8-sig", newline="") as handle:
                candidates = list(csv.DictReader(handle))
            assert len(candidates) == 1
            assert candidates[0]["final_action"] == "remove"
            assert candidates[0]["decision_maker"] == "human"
            assert candidates[0]["run_status"] == ("interrupted" if outcome == "interrupted" else "failed")
            assert candidates[0]["decision_status"] == ("partially_reviewed" if outcome == "incomplete" else "reviewed")
            pipeline._finish_usage_tracking.assert_called_once()
            if outcome == "incomplete":
                pipeline._run_application.assert_not_called()


def test_force_stopped_process_preserves_completed_lexicon_checkpoint() -> None:
    import csv
    import subprocess
    import sys

    with TemporaryDirectory() as directory:
        path = Path(directory) / "learned.jsonl"
        code = f"""
import os
from test_rule_first import _document
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.detection.lexicon import LearnedLexicon
from spec_redaction.detection.rule_detector import RuleDetector
from spec_redaction.policy.engine import PolicyEngine
from spec_redaction.models.finding import Finding
pipeline = RedactionPipeline.__new__(RedactionPipeline)
pipeline.settings_config = {{'detection': {{'rule_first_enabled': True}}}}
pipeline.rule_detector = RuleDetector('configs/rules.yaml')
pipeline.policy_engine = PolicyEngine()
pipeline.learned_lexicon = LearnedLexicon({str(path)!r})
pipeline._active_usage_record = {{'run_id': 'force-stop'}}
pipeline.settings_config['paths'] = {{'reports_dir': {str(Path(directory) / 'reports')!r}}}
pipeline._start_candidate_report('source.pdf', 'output.pdf', 'autonomous', 'process_document', 'force-stop', {{}})
document = _document('Acme LLC')
finding = Finding(entity_text='Acme LLC', entity_type='named_supplier', source='llm',
                  confidence=0.9, llm_action='pseudonymize', spans=document.spans)
pipeline._checkpoint_detected_decisions(document, [finding], [])
pipeline._checkpoint_candidate_report([finding], stage='llm_review')
os._exit(7)
"""
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert completed.returncode == 7, completed.stderr
        saved = LearnedLexicon(path).entries
        assert len(saved) == 1 and saved[0]["text"] == "Acme LLC"
        assert saved[0]["source"] == "llm" and saved[0]["support"] == 1
        assert saved[0]["learning_run_id"] == "force-stop"
        with (Path(directory) / "reports" / "candidates" / "source_candidates_force-stop.csv").open(encoding="utf-8-sig", newline="") as handle:
            candidates = list(csv.DictReader(handle))
        assert len(candidates) == 1 and candidates[0]["entity_text"] == "Acme LLC"
        assert candidates[0]["run_status"] == "in_progress"
        assert candidates[0]["decision_status"] == "pending"


if __name__ == "__main__":
    test_learned_lexicon_probation_and_scopes()
    test_candidate_scoring_and_technical_exclusions()
    test_location_candidates_require_context_and_state_zip()
    test_rule_first_uses_lexicon_and_verifies_only_midband_candidates()
    test_labeled_bod_and_site_address_rules_emit_span_findings()
    test_dates_and_phone_numbers_use_contextual_rules()
    test_confirmed_decisions_feed_probationary_lexicon()
    print("All rule-first regression checks passed")
