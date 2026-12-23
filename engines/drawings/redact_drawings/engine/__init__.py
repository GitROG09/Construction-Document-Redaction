"""
Processing engine: planning, four-pass execution, candidate scanning, verification, and runners.
"""

from .planner import plan_page, page_boxes
from .executor import apply_plan, preview_plan, scrub, _apply
from .scanner import scan, write_csv, read_csv_terms, resolve_terms
from .verifier import (
    verify,
    verify_terms,
    verify_hidden,
    audit,
    report,
    redaction_preserves_layout,
    layout_warning,
    _trace_strings,
)
from .runner import run, resolve_workers, _batch_one, _process_pages, _redact_chunk

