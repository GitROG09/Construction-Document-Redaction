import csv
from pathlib import Path
from redact_drawings.core.models import Cand
from redact_drawings.engine.scanner import write_csv, read_csv_terms, resolve_terms
import fitz


def test_write_csv_medium_redact(tmp_path: Path):
    cands = [
        Cand(text="John Doe Architects, LLC", cat="company_legal", conf="high", pages=[1], hits=1, ctx="Title block"),
        Cand(text="Acme Architecture & Engineering", cat="company_descriptive", conf="medium", pages=[1], hits=1, ctx="Title block"),
        Cand(text="RASTER_LOGO: p1 [0.8, 0.8, 0.95, 0.95]", cat="raster_logo", conf="medium", pages=[1], hits=1, ctx="Logo mark"),
        Cand(text="John Doe", cat="possible_person", conf="low", pages=[1], hits=1, ctx="Random text note"),
    ]

    csv_path = tmp_path / "test_candidates.csv"
    write_csv(cands, csv_path)

    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    row_map = {r["TEXT"]: r["DECISION"] for r in rows}

    # High confidence -> redact
    assert row_map["John Doe Architects, LLC"] == "redact"

    # Medium confidence -> redact (instead of review)
    assert row_map["Acme Architecture & Engineering"] == "redact"
    assert row_map["RASTER_LOGO: p1 [0.8, 0.8, 0.95, 0.95]"] == "redact"

    # Low confidence -> review
    assert row_map["John Doe"] == "review"

    # Reading terms to redact should include both high and medium
    terms_to_redact = read_csv_terms(csv_path)
    assert "John Doe Architects, LLC" in terms_to_redact
    assert "Acme Architecture & Engineering" in terms_to_redact
    assert "RASTER_LOGO: p1 [0.8, 0.8, 0.95, 0.95]" in terms_to_redact
    assert "John Doe" not in terms_to_redact

