"""Explicit, file-bound human acceptance of quarantined PDFs."""
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import fitz

from ..concurrency import atomic_write_text, shared_state_lock

SCHEMA = "spec-redaction.quarantine-review.v1"
BINDING_FIELDS = (
    "schema", "created_at", "input_pdf", "input_sha256", "quarantine_path",
    "quarantine_sha256", "output_pdf", "verification",
)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(report):
    payload = {field: report[field] for field in BINDING_FIELDS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _write_report(path, report):
    atomic_write_text(path, json.dumps(report, indent=2) + "\n")


def _validate_paths(quarantined_pdf, input_pdf, output_pdf):
    quarantined, original, output = (Path(path).resolve() for path in (quarantined_pdf, input_pdf, output_pdf))
    if quarantined.parent.name != "quarantine" or output.parent != quarantined.parent.parent:
        raise ValueError("Release must be from an output/quarantine directory to its parent output directory")
    if any(path.suffix.lower() != ".pdf" for path in (quarantined, original, output)):
        raise ValueError("Original, quarantined, and output paths must be PDFs")
    if not quarantined.is_file() or not original.is_file():
        raise ValueError("The exact quarantined PDF and original PDF must both exist")
    if original in (quarantined, output) or output == quarantined:
        raise ValueError("Release cannot replace the original or quarantined PDF")
    if output.exists():
        raise ValueError("Output already exists; release never overwrites an existing file")
    return quarantined, original, output


def prepare_release_report(quarantined_pdf, input_pdf, output_pdf, *, report_path=None, verification=None):
    """Record immutable review evidence; approval defaults to false."""
    with shared_state_lock():
        quarantined, original, output = _validate_paths(quarantined_pdf, input_pdf, output_pdf)
        destination = Path(report_path).resolve() if report_path else quarantined.with_suffix(".review.json")
        if destination.suffix.lower() != ".json" or destination.exists():
            raise ValueError("Approval report must be a new .json file")
        report = {
            "schema": SCHEMA,
            "status": "quarantined",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_pdf": str(original),
            "input_sha256": _file_hash(original),
            "quarantine_path": str(quarantined),
            "quarantine_sha256": _file_hash(quarantined),
            "output_pdf": str(output),
            "machine_verification_passed": False,
            "verification": json.loads(json.dumps(verification if verification is not None else {
                "success": False, "issues": ["No automated report supplied; compare this exact PDF with its original."],
            }, default=str)),
            "approval": {
                "approved": False, "reviewer": "", "notes": "",
                "accept_remaining_issues": False,
            },
            "release": None,
        }
        report["binding_sha256"] = _binding(report)
        _write_report(destination, report)
        return str(destination)


def _check_pdf(path, *, expected_pages=None, check_hidden=False):
    with fitz.open(stream=Path(path).read_bytes(), filetype="pdf") as document:
        if document.needs_pass or document.is_encrypted or not len(document) or document.is_repaired:
            raise ValueError("Release requires a readable, unencrypted, structurally intact PDF")
        if expected_pages is not None and len(document) != expected_pages:
            raise ValueError("Quarantined PDF page count differs from the original")
        if check_hidden:
            fields = ("author", "creator", "producer", "title", "subject", "keywords", "creationDate", "modDate")
            if (any(document.metadata.get(field) for field in fields) or document.get_xml_metadata()
                    or document.get_toc() or document.embfile_count()):
                raise ValueError("Hidden metadata remains; human acceptance cannot bypass metadata scrubbing")
        for page in document:
            page.get_text()
            if check_hidden and (page.first_annot or page.first_widget or page.get_links()):
                raise ValueError("Annotations, form fields, or links remain in the quarantined PDF")
        return len(document)


def release_quarantined_report(report_path):
    """Release an approved file without changing machine verification or learning."""
    with shared_state_lock():
        report_path = Path(report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (not isinstance(report, dict) or report.get("schema") != SCHEMA
                or report.get("status") != "quarantined" or report.get("release") is not None):
            raise ValueError("Use an unreleased file-bound approval report, not a legacy results JSON")
        if not all(field in report for field in BINDING_FIELDS) or _binding(report) != report.get("binding_sha256"):
            raise ValueError("Report evidence changed; edit only its approval section")
        if report.get("machine_verification_passed") is not False:
            raise ValueError("Do not change machine verification results to approve a release")
        approval = report.get("approval")
        if (not isinstance(approval, dict) or approval.get("approved") is not True
                or approval.get("accept_remaining_issues") is not True):
            raise ValueError("Approval requires approved: true and accept_remaining_issues: true as JSON booleans")
        if any(not isinstance(approval.get(field), str) or not approval[field].strip() for field in ("reviewer", "notes")):
            raise ValueError("Approval requires a reviewer name and notes explaining acceptance of remaining issues")
        quarantined, original, output = _validate_paths(
            report["quarantine_path"], report["input_pdf"], report["output_pdf"],
        )
        if _file_hash(quarantined) != report["quarantine_sha256"] or _file_hash(original) != report["input_sha256"]:
            raise ValueError("PDF hash mismatch; this approval does not belong to these exact files")
        pages = _check_pdf(original)
        _check_pdf(quarantined, expected_pages=pages, check_hidden=True)
        created = False
        try:
            with output.open("xb") as destination:
                created = True
                with quarantined.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                destination.flush()
                os.fsync(destination.fileno())
            if _file_hash(output) != report["quarantine_sha256"]:
                raise ValueError("Released copy does not match the reviewed PDF")
            report["status"] = "released_with_human_override"
            report["release"] = {
                "released_at": datetime.now(timezone.utc).isoformat(),
                "reviewer": approval["reviewer"], "notes": approval["notes"],
                "output_pdf": str(output), "sha256": report["quarantine_sha256"],
                "machine_verification_passed": False, "accepted_remaining_issues": True,
            }
            _write_report(report_path, report)
        except Exception:
            if created:
                output.unlink()
            raise
        try:
            quarantined.unlink()
        except OSError as exc:
            report["release"]["quarantine_copy_retained"] = True
            report["release"]["cleanup_error"] = str(exc)
            _write_report(report_path, report)
        return report