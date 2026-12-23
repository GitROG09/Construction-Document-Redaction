"""Regression coverage for protective word-level overlap resolution."""
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory

import pymupdf

from spec_redaction.apply.redactor import Redactor
from spec_redaction.apply.metadata_scrub import MetadataScrubber
from spec_redaction.ingestion.extractor import extract_text_with_coordinates
from spec_redaction.models.cluster import ActionType, EntityCluster
from spec_redaction.models.document import Span
from spec_redaction.models.enums import DecisionMaker, EntityType
from spec_redaction.pipeline import RedactionPipeline
from spec_redaction.pseudonymize.mapper import Pseudonymizer
from spec_redaction.verify.verifier import Verifier


def _cluster(
    cluster_id: str,
    canonical: str,
    entity_type: EntityType,
    occurrences: list[list[Span]],
) -> EntityCluster:
    spans = [span for occurrence in occurrences for span in occurrence]
    return EntityCluster(
        cluster_id=cluster_id,
        canonical_text=canonical,
        variants=[canonical],
        entity_type=entity_type,
        total_occurrences=len(occurrences),
        pages=sorted({span.page_number for span in spans}),
        proposed_action=ActionType.PSEUDONYMIZE,
        proposed_by=DecisionMaker.AUTO,
        confidence=0.99,
        spans=spans,
        occurrences=occurrences,
    )


def test_mapping_csv_matches_actual_pdf_insertions_and_blackout() -> None:
    import csv

    for mode in ("normal", "blackout", "interrupted"):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source.pdf", root / "output.pdf"
            texts = ["Acme Construction LLC", "Kept Company", "Removed Company", "Custom Supplier", "Covered Company"]
            with pymupdf.open() as document:
                for _page_number in range(2):
                    page = document.new_page()
                    for index, text in enumerate(texts):
                        page.insert_text((72, 100 + index * 50), text)
                document.save(source)
            extracted = extract_text_with_coordinates(str(source))
            lines = {}
            for span in extracted.spans:
                lines.setdefault((span.page_number, span.block_number, span.line_number), []).append(span)
            occurrences = {text: [] for text in texts}
            for spans in lines.values():
                spans.sort(key=lambda span: span.word_number)
                occurrences[" ".join(span.text for span in spans)].append(spans)
            clusters = [
                _cluster(str(index), text, EntityType.NAMED_SUPPLIER, occurrences[text])
                for index, text in enumerate(texts)
            ]
            clusters[0].entity_id = "shared-acme"
            clusters.append(_cluster("covered-remove", texts[-1], EntityType.PROJECT_NUMBER, occurrences[texts[-1]]))
            mapping_path = root / "mapping.json"
            mapper = Pseudonymizer(mapping_file_path=str(mapping_path), labels={"named_supplier": "ORG"})
            mapper.get_pseudonym("Unrelated Historical LLC", EntityType.NAMED_SUPPLIER)
            reused = mapper.get_pseudonym(texts[0], EntityType.NAMED_SUPPLIER, "shared-acme")
            for text in (texts[1], texts[2], texts[4]):
                mapper.get_pseudonym(text, EntityType.NAMED_SUPPLIER)
            mapper.register_pseudonym(texts[3], EntityType.NAMED_SUPPLIER, "SPECIAL_42")
            before = mapping_path.read_bytes()
            decisions = [
                {"cluster_id": "0", "action": "pseudonymize", "scope": "specific_pages", "applies_to_pages": [1]},
                {"cluster_id": "1", "action": "keep"},
                {"cluster_id": "2", "action": "remove"},
                {"cluster_id": "3", "action": "pseudonymize", "pseudonym": "SPECIAL_42"},
                {"cluster_id": "4", "action": "pseudonymize"},
                {"cluster_id": "covered-remove", "action": "remove"},
            ]
            pipeline = RedactionPipeline.__new__(RedactionPipeline)
            pipeline.settings_config = {"paths": {"reports_dir": str(root / "reports")}}
            pipeline.redaction_style = "blackout" if mode == "blackout" else None
            pipeline.redactor = Redactor(mapper)
            pipeline.metadata_scrubber = MetadataScrubber()
            previous_callback = object()
            pipeline.redactor.pseudonym_callback = previous_callback
            result = {"success": False}
            pipeline._start_candidate_report(
                str(source), str(output), "autonomous", "process_document", mode, result,
            )
            if mode == "interrupted":
                record = pipeline._record_pseudonym_mapping

                def interrupt(*args):
                    record(*args)
                    raise KeyboardInterrupt()

                pipeline._record_pseudonym_mapping = interrupt
            try:
                applied = pipeline._run_application(str(source), str(output), clusters, decisions)
            except KeyboardInterrupt:
                assert mode == "interrupted"
                pipeline._finish_candidate_report(result)
            else:
                assert mode != "interrupted" and applied["success"], applied
                result["success"] = True
                pipeline._finish_candidate_report(result)
            assert pipeline.redactor.pseudonym_callback is previous_callback
            assert mapping_path.read_bytes() == before
            assert Path(result["pseudonym_csv_path"]).name == f"source_mappings_{mode}.csv"
            assert Path(result["pseudonym_csv_path"]).parent == root / "reports" / "mappings"
            assert Path(result["candidate_csv_path"]).parent == root / "reports" / "candidates"
            assert {path.name for path in (root / "reports").iterdir()} == {"candidates", "mappings"}
            with Path(result["pseudonym_csv_path"]).open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if mode == "blackout":
                assert rows == []
            elif mode == "interrupted":
                assert len(rows) == 1 and rows[0]["run_status"] == "interrupted"
                assert rows[0]["pseudonym"] == reused and rows[0]["original_identity"] == texts[0]
            else:
                assert {row["pseudonym"] for row in rows} == {reused, "SPECIAL_42"}
                by_label = {row["pseudonym"]: row for row in rows}
                assert by_label[reused]["pages"] == "1" and by_label[reused]["original_identity"] == texts[0]
                assert by_label["SPECIAL_42"]["pages"] == "1;2" and by_label["SPECIAL_42"]["original_identity"] == texts[3]
                assert all(row["run_status"] == "completed" for row in rows)
                with pymupdf.open(output) as document:
                    assert reused in document[0].get_text() and reused not in document[1].get_text()
                    assert texts[0] in document[1].get_text()
                    for page in document:
                        text = page.get_text()
                        assert "SPECIAL_42" in text and texts[1] in text
                        assert all(removed not in text for removed in texts[2:])


def test_native_warranty_text_survives_pdf_writers() -> None:
    original = Path(__file__).parent / "data/input/ACLS PG1 100% DD Specifications.pdf"
    if not original.is_file():
        return
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "warranty.pdf"
        with pymupdf.open(original) as document, pymupdf.open() as sample:
            sample.insert_pdf(document, from_page=72, to_page=72)
            sample.set_metadata({"author": "PRIVATE TEST AUTHOR"})
            expected = Counter(word[4] for word in sample[0].get_text("words"))
            sample.save(source)
        for writer in ("redactor", "metadata", "combined"):
            output = root / f"{writer}.pdf"
            if writer != "metadata":
                result = Redactor().redact_document(str(source), str(output), [], [])
                assert result["success"], result
            if writer != "redactor":
                MetadataScrubber().scrub_all_metadata(
                    str(source) if writer == "metadata" else str(output), str(output),
                )
            with pymupdf.open(output) as document:
                assert Counter(word[4] for word in document[0].get_text("words")) == expected, writer
                if writer != "redactor":
                    assert not document.metadata.get("author")

        targeted_source = root / "targeted_source.pdf"
        with pymupdf.open(source) as document:
            document[0].insert_text((20, 20), "PRIVATE-914")
            document.save(targeted_source)
        extracted = extract_text_with_coordinates(str(targeted_source))
        spans = [span for span in extracted.spans if span.text == "PRIVATE-914"]
        assert len(spans) == 1
        cluster = _cluster("private", "PRIVATE-914", EntityType.PROJECT_NUMBER, [spans])
        output = root / "targeted_output.pdf"
        result = Redactor().redact_document(
            str(targeted_source), str(output), [cluster], [{"cluster_id": "private", "action": "remove"}],
        )
        assert result["success"], result
        MetadataScrubber().scrub_all_metadata(str(output))
        with pymupdf.open(output) as document:
            assert "PRIVATE-914" not in document[0].get_text()
            remaining = Counter(word[4] for word in document[0].get_text("words"))
        issues = Verifier().find_collateral_loss(
            str(targeted_source), str(output), [cluster], [{"cluster_id": "private", "action": "remove"}],
        )
        assert bool(expected - remaining) == bool(issues), (remaining, issues)
        if issues:
            assert all("non-target text lost" in issue for issue in issues), issues


def test_remove_wins_over_project_pseudonym_at_footer() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "redacted.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "DC Type F Product Design Development V1.1")
        page.insert_text((72, 677), "DCTypeF")
        doc.save(source)
        doc.close()

        extracted = extract_text_with_coordinates(str(source))
        by_line: dict[tuple[int, int, int], list[Span]] = {}
        for span in extracted.spans:
            by_line.setdefault(
                (span.page_number, span.block_number, span.line_number), []
            ).append(span)
        lines = [
            sorted(spans, key=lambda span: span.word_number)
            for spans in by_line.values()
        ]
        project_line = next(
            line for line in lines if "Product" in {span.text for span in line}
        )
        footer_line = next(
            line for line in lines if [span.text for span in line] == ["DCTypeF"]
        )
        project = _cluster(
            "project",
            "DC Type F Product Design Development V1.1",
            EntityType.PROJECT_NAME,
            [project_line, footer_line],
        )
        footer = _cluster(
            "footer",
            "DCTypeF",
            EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS,
            [footer_line],
        )
        decisions = [
            {
                "cluster_id": "project",
                "action": ActionType.PSEUDONYMIZE.value,
                "scope": "all",
                "applies_to_pages": [1],
            },
            {
                "cluster_id": "footer",
                "action": ActionType.REMOVE.value,
                "scope": "all",
                "applies_to_pages": [1],
            },
        ]

        result = Redactor(
            Pseudonymizer(namespace_prefix="PROJ")
        ).redact_document(str(source), str(output), [project, footer], decisions)

        assert result["success"] is True
        assert result["skipped"] == []
        result_doc = pymupdf.open(output)
        text = result_doc[0].get_text()
        result_doc.close()
        assert "DCTypeF" not in text
        assert "PROJ_1" in text


def test_partial_phrase_override_pseudonymizes_first_segment_only() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "redacted.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Alpha Beta Gamma")
        doc.save(source)
        doc.close()

        extracted = extract_text_with_coordinates(str(source))
        occurrence = sorted(extracted.spans, key=lambda span: span.word_number)
        phrase = _cluster(
            "phrase", "Alpha Beta Gamma", EntityType.PROJECT_NAME, [occurrence]
        )
        targeted = _cluster(
            "target", "Beta", EntityType.PROJECT_NUMBER, [[occurrence[1]]]
        )
        decisions = [
            {
                "cluster_id": "phrase",
                "action": ActionType.PSEUDONYMIZE.value,
                "scope": "all",
                "applies_to_pages": [1],
            },
            {
                "cluster_id": "target",
                "action": ActionType.REMOVE.value,
                "scope": "all",
                "applies_to_pages": [1],
            },
        ]

        result = Redactor(
            Pseudonymizer(namespace_prefix="PROJ")
        ).redact_document(str(source), str(output), [phrase, targeted], decisions)

        assert result["success"] is True
        result_doc = pymupdf.open(output)
        text = result_doc[0].get_text()
        result_doc.close()
        assert text.count("PROJ_1") == 1
        assert "Alpha" not in text
        assert "Beta" not in text
        assert "Gamma" not in text


def test_remove_wins_across_duplicate_physical_text_layers() -> None:
    with TemporaryDirectory() as directory:
        source = Path(directory) / 'source.pdf'
        output = Path(directory) / 'output.pdf'
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 100), 'Acme')
            page.insert_text((72, 100), 'Acme')
            document.save(source)
        spans = extract_text_with_coordinates(str(source)).spans
        assert len(spans) == 2
        pseudonym = _cluster('pseudo', 'Acme', EntityType.OWNER_CLIENT_NAME, [[spans[0]]])
        remove = _cluster('remove', 'Acme', EntityType.HEADER_FOOTER_PROJECT_IDENTIFIERS, [[spans[1]]])
        decisions = [
            {'cluster_id': 'pseudo', 'action': 'pseudonymize'},
            {'cluster_id': 'remove', 'action': 'remove'},
        ]
        result = Redactor(Pseudonymizer()).redact_document(
            str(source), str(output), [pseudonym, remove], decisions
        )
        assert result['success'], result
        assert result['assignments'] == 1, result
        with pymupdf.open(output) as document:
            assert document[0].get_text().strip() == ''


def test_remove_prevents_replacement_from_overlapping_text_layer() -> None:
    with TemporaryDirectory() as directory:
        source = Path(directory) / 'source.pdf'
        output = Path(directory) / 'output.pdf'
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 100), 'Alpha')
            page.insert_text((72, 100), 'Zeta Branch')
            document.save(source)
        spans = extract_text_with_coordinates(str(source)).spans
        removed = [span for span in spans if span.text == 'Alpha']
        replaced = [span for span in spans if span.text != 'Alpha']
        assert removed and len(replaced) == 2
        clusters = [
            _cluster('remove', 'Alpha', EntityType.PROJECT_NAME, [removed]),
            _cluster('pseudo', 'Zeta Branch', EntityType.OWNER_CLIENT_NAME, [replaced]),
        ]
        decisions = [
            {'cluster_id': 'remove', 'action': 'remove'},
            {'cluster_id': 'pseudo', 'action': 'pseudonymize'},
        ]
        result = Redactor(Pseudonymizer()).redact_document(str(source), str(output), clusters, decisions)
        assert result['success'], result
        with pymupdf.open(output) as document:
            assert document[0].get_text().strip() == ''


def test_planner_reports_unresolved_flag_without_writing_output() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.pdf"
        output = root / "redacted.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), "Sensitive Project")
        doc.save(source)
        doc.close()
        spans = extract_text_with_coordinates(str(source)).spans
        cluster = _cluster(
            "flagged",
            "Sensitive Project",
            EntityType.PROJECT_NAME,
            [spans],
        )
        result = Redactor().redact_document(
            str(source),
            str(output),
            [cluster],
            [{
                "cluster_id": "flagged",
                "action": ActionType.FLAG.value,
                "scope": "all",
                "applies_to_pages": [1],
            }],
        )
        assert result["success"] is False
        assert result["skipped"]
        assert not output.exists()


def test_pipeline_blocks_metadata_scrubbing_on_incomplete_redaction() -> None:
    class RedactorStub:
        def redact_document(self, *_args: object) -> dict:
            return {
                "success": False,
                "skipped": [{"page": 1, "word": "DCTypeF"}],
            }

    class MetadataScrubberStub:
        def scrub_all_metadata(self, _path: str) -> bool:
            raise AssertionError("metadata scrubbing must not run after failure")

    pipeline = RedactionPipeline.__new__(RedactionPipeline)
    pipeline.redactor = RedactorStub()
    pipeline.metadata_scrubber = MetadataScrubberStub()

    result = pipeline._run_application("input.pdf", "output.pdf", [], [])

    assert result["success"] is False
    assert result["redaction"]["skipped"][0]["word"] == "DCTypeF"


def test_quarantine_preserves_existing_failed_output() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        output = root / "redacted.pdf"
        quarantine = root / "quarantine"
        quarantine.mkdir()
        (quarantine / output.name).write_bytes(b"previous")
        output.write_bytes(b"current")

        moved = RedactionPipeline._quarantine_output(str(output))

        assert moved is not None
        assert Path(moved).read_bytes() == b"current"
        assert (quarantine / output.name).read_bytes() == b"previous"
        assert not output.exists()


if __name__ == "__main__":
    test_remove_wins_over_project_pseudonym_at_footer()
    test_partial_phrase_override_pseudonymizes_first_segment_only()
    test_remove_wins_across_duplicate_physical_text_layers()
    test_remove_prevents_replacement_from_overlapping_text_layer()
    test_planner_reports_unresolved_flag_without_writing_output()
    test_pipeline_blocks_metadata_scrubbing_on_incomplete_redaction()
    test_quarantine_preserves_existing_failed_output()
    print("All redactor overlap regression checks passed.")
