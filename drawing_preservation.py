"""Conservative page-level native-text preservation check for drawing outputs."""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import fitz
from redact_drawings.core.config import ALWAYS_REDACT


def words(text):
    return Counter(re.findall(r"\w+", text.casefold()))


def check(source, output, candidate_csv):
    with Path(candidate_csv).open(encoding="utf-8-sig", newline="") as stream:
        terms = [
            row["TEXT"].strip() for row in csv.DictReader(stream)
            if (row.get("DECISION") or "").strip().lower() in {"redact", "y", "yes", "1", "true"}
            and (row.get("TEXT") or "").strip()
        ]
    terms.extend(ALWAYS_REDACT)
    patterns = [
        re.compile(r"(?<!\w)" + re.escape(term).replace(r"\ ", r"\s+") + r"(?!\w)", re.IGNORECASE)
        for term in sorted(set(terms), key=len, reverse=True) if term.strip()
    ]
    with fitz.open(source) as original, fitz.open(output) as result:
        if original.page_count != result.page_count:
            print("Preservation check failed: page count changed.", file=sys.stderr)
            return 1
        failures = []
        for index, (before, after) in enumerate(zip(original, result), 1):
            source_text = before.get_text("text")
            for pattern in patterns:
                source_text = pattern.sub(" ", source_text)
            missing = words(source_text) - words(after.get_text("text"))
            if missing:
                failures.append((index, sum(missing.values())))
        if failures:
            for page, count in failures:
                print(f"Preservation check failed: page {page} lost {count} unapproved native text token(s).", file=sys.stderr)
            return 1
    print("PASS - no unapproved native text tokens lost on any drawing page.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: drawing_preservation.py SOURCE OUTPUT CANDIDATES")
    raise SystemExit(check(*sys.argv[1:]))
