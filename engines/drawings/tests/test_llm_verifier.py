import csv
from pathlib import Path
from redact_drawings.core.models import Cand
from redact_drawings.engine.llm_verifier import (
    filter_low_confidence_rows,
    parse_llm_response,
    verify_low_confidence_csv,
    verify_low_confidence_candidates,
)


def test_strict_isolation_of_high_medium():
    rows = [
        {"TEXT": "Summit Architects, LLC", "CATEGORY": "company_legal", "CONFIDENCE": "high", "DECISION": "redact"},
        {"TEXT": "Acme Engineering", "CATEGORY": "company_descriptive", "CONFIDENCE": "medium", "DECISION": "redact"},
        {"TEXT": "Control Joint", "CATEGORY": "possible_person", "CONFIDENCE": "low", "DECISION": "review"},
        {"TEXT": "Alice Wonderland", "CATEGORY": "possible_person", "CONFIDENCE": "low", "DECISION": "review"},
    ]

    low_rows, non_low_rows = filter_low_confidence_rows(rows)

    # STRICT: High and Medium are filtered out completely
    assert len(non_low_rows) == 2
    assert all(r["CONFIDENCE"].lower() in ("high", "medium") for r in non_low_rows)

    # ONLY Low confidence items remain
    assert len(low_rows) == 2
    assert all(r["CONFIDENCE"].lower() == "low" for r in low_rows)


def test_parse_llm_response_variations():
    # 1. Standard structured JSON
    r1 = '{"verdicts": [{"id": 0, "redact": false}, {"id": 1, "redact": true}]}'
    assert parse_llm_response(r1) == {0: False, 1: True}

    # 2. Markdown fenced JSON
    r2 = '```json\n{"verdicts": [{"id": 0, "redact": true}]}\n```'
    assert parse_llm_response(r2) == {0: True}

    # 3. Flat dictionary
    r3 = '{"0": false, "1": true}'
    assert parse_llm_response(r3) == {0: False, 1: True}


def test_verify_low_confidence_csv_with_mock(tmp_path: Path):
    csv_file = tmp_path / "candidates.csv"
    with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["DECISION", "TEXT", "CATEGORY", "CONFIDENCE", "HITS", "PAGES", "CONTEXT"])
        w.writerow(["redact", "Summit Architects, LLC", "company_legal", "high", "3", "1,2,3", "Architect of Record"])
        w.writerow(["redact", "Apex Engineering", "company_descriptive", "medium", "2", "1,2", "Structural Consultant"])
        w.writerow(["review", "Control Joint", "possible_person", "low", "1", "1", "Provide 1/2in Control Joint"])
        w.writerow(["review", "Robert Frost", "possible_person", "low", "1", "1", "Drawn by: Robert Frost"])

    # Mock client that ensures High/Medium are NEVER received
    def mock_llm_client(items):
        for it in items:
            # Assert only low confidence items are passed
            assert it["text"] != "Summit Architects, LLC"
            assert it["text"] != "Apex Engineering"
        # Item 0 is 'Control Joint' -> False (architectural term)
        # Item 1 is 'Robert Frost' -> True (human name)
        return {0: False, 1: True}

    out_csv = tmp_path / "candidates_verified.csv"
    stats = verify_low_confidence_csv(csv_file, out_path=out_csv, custom_client=mock_llm_client)

    assert stats["total"] == 4
    assert stats["skipped_high_medium"] == 2
    assert stats["low_sent"] == 2
    assert stats["low_redacted"] == 1

    with out_csv.open("r", encoding="utf-8-sig") as f:
        rows = {r["TEXT"]: r for r in csv.DictReader(f)}

    # High and Medium remain untouched
    assert rows["Summit Architects, LLC"]["DECISION"] == "redact"
    assert rows["Apex Engineering"]["DECISION"] == "redact"

    # Low: 'Control Joint' remained review
    assert rows["Control Joint"]["DECISION"] == "review"

    # Low: 'Robert Frost' was verified and promoted to redact
    assert rows["Robert Frost"]["DECISION"] == "redact"
    assert "[LLM verified]" in rows["Robert Frost"]["CONTEXT"]


def test_verify_low_confidence_in_memory():
    cands = [
        Cand("Summit Architects, LLC", "company_legal", "high", [1], 1, "Architect"),
        Cand("Expansion Joint", "possible_person", "low", [1], 1, "Floor joint"),
        Cand("John Doe", "possible_person", "low", [1], 1, "Project Architect: John Doe"),
    ]

    def mock_llm_client(items):
        assert len(items) == 2  # Only the two low candidates
        return {0: False, 1: True}

    promoted = verify_low_confidence_candidates(cands, custom_client=mock_llm_client)
    assert promoted == 1

    # High untouched
    assert cands[0].conf == "high"

    # Expansion Joint kept as low
    assert cands[1].conf == "low"

    # John Doe promoted to medium
    assert cands[2].conf == "medium"
    assert "[LLM verified]" in cands[2].ctx

