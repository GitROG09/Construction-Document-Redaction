from pathlib import Path
from redact_drawings.core.models import Cand
from redact_drawings.engine.scanner import resolve_terms
import redact_drawings.core.config as config
from unittest.mock import patch


def test_resolve_terms_unified_rules_and_llm(tmp_path: Path):
    # Create test review CSV with High, Medium, and Low candidates
    review_csv = tmp_path / "test_review.csv"
    with review_csv.open("w", newline="", encoding="utf-8-sig") as f:
        f.write("DECISION,TEXT,CATEGORY,CONFIDENCE,HITS,PAGES,CONTEXT\n")
        f.write("redact,Summit Architects,company_legal,high,1,1,Architect\n")
        f.write("redact,Apex Engineering,company_descriptive,medium,1,1,Engineering\n")
        f.write("review,Alice Smith,possible_person,low,1,1,Drawn by: Alice Smith\n")
        f.write("review,Control Joint,possible_person,low,1,1,Provide Control Joint\n")

    # Mock custom LLM client that approves Alice Smith (id 0) and rejects Control Joint (id 1)
    def mock_llm_client(items):
        return {0: True, 1: False}

    with patch("redact_drawings.engine.llm_verifier.has_llm_credentials", return_value=True):
        with patch("redact_drawings.engine.llm_verifier.call_llm_api"):
            with patch("redact_drawings.engine.llm_verifier.parse_llm_response", return_value={0: True, 1: False}):
                terms = resolve_terms(tmp_path / "dummy.pdf", review=review_csv, extra=[], auto=False)

    # 1. Rules: High and Medium are included
    assert "Summit Architects" in terms
    assert "Apex Engineering" in terms

    # 2. LLM: Alice Smith was verified and included
    assert "Alice Smith" in terms

    # 3. LLM: Control Joint was rejected and NOT included
    assert "Control Joint" not in terms

