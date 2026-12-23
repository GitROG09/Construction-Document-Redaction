"""
Redact Drawings: PDF redaction for drawing sets.
Accurate redaction for visible text, logos, and hidden content under black boxes.
"""

from .cli import main
from .engine.runner import run, process_uploaded_pdf, partition_page_chunks
from .engine.scanner import scan, resolve_terms, write_csv, read_csv_terms
from .engine.verifier import verify, verify_terms, verify_hidden, audit
from .engine.llm_verifier import verify_low_confidence_csv, verify_low_confidence_candidates

__all__ = [
    "main",
    "run",
    "process_uploaded_pdf",
    "partition_page_chunks",
    "scan",
    "resolve_terms",
    "write_csv",
    "read_csv_terms",
    "verify",
    "verify_terms",
    "verify_hidden",
    "audit",
    "verify_low_confidence_csv",
    "verify_low_confidence_candidates",
]

