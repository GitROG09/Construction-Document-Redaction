#!/usr/bin/env python3
"""
Portable All-in-One PDF Redaction Pipeline for Architectural & Engineering Drawings.

Usage:
    # Single file:
    python run_redaction.py "path/to/drawing.pdf"

    # Single file with custom output directory and 8 workers:
    python run_redaction.py "path/to/drawing.pdf" -o "path/to/output" -w 8

    # Entire folder of drawings:
    python run_redaction.py --dir "path/to/drawings_folder" -o "path/to/output" -w 8

    # Pure rule-based mode (no LLM / no API key required):
    python run_redaction.py "path/to/drawing.pdf" --no-llm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# Ensure root package is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(SCRIPT_DIR / ".env")
except ImportError:
    pass

import fitz

from redact_drawings.core import config
from redact_drawings.engine.scanner import scan, write_csv, resolve_terms
from redact_drawings.engine.llm_verifier import (
    verify_low_confidence_candidates,
    has_llm_credentials,
    get_token_usage,
    reset_token_usage,
)
from redact_drawings.engine.runner import run


def clean_prefix(path: Path) -> str:
    """Create a safe filename prefix from a drawing file name."""
    clean = re.sub(r"[^A-Za-z0-9_\-\.]+", "_", path.stem).strip("_")
    return clean or "drawing"


def process_drawing(
    file_path: Path,
    out_dir: Path,
    workers: int = 0,
    generate_preview: bool = False,
    disable_llm: bool = False,
    scan_only: bool = False,
) -> dict:
    file_path = file_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = clean_prefix(file_path)
    csv_path = out_dir / f"{prefix}_Candidate.csv"
    redacted_path = out_dir / f"{prefix}_redacted.pdf"
    preview_path = out_dir / f"{prefix}_preview.pdf" if generate_preview else None

    # Auto worker determination
    resolved_workers = workers if workers > 0 else max(1, min(os.cpu_count() or 1, 8))

    print(f"\n{'='*75}", flush=True)
    print(f"PROCESSING: {file_path.name}", flush=True)
    print(f"Directory:  {file_path.parent}", flush=True)
    print(f"Output Dir: {out_dir}", flush=True)
    print(f"Workers:    {resolved_workers}", flush=True)
    print(f"{'='*75}", flush=True)

    reset_token_usage()
    t0 = time.time()

    # Step 1: Scan for candidates
    doc = fitz.open(file_path)
    total_pages = doc.page_count
    print(f"[1/4] Scanning {total_pages} page(s) ...", flush=True)
    candidates = scan(doc)
    doc.close()

    conf_counts = defaultdict(int)
    for c in candidates:
        conf_counts[c.conf] += 1
    print(
        f"      Found {len(candidates)} candidates: "
        f"high={conf_counts['high']}, medium={conf_counts['medium']}, low={conf_counts['low']}",
        flush=True,
    )

    # Step 2: LLM Verification for Low-Confidence
    promoted = 0
    if not disable_llm and config.LLM_VERIFY_ENABLED and has_llm_credentials():
        low_count = conf_counts["low"]
        if low_count > 0:
            print(f"[2/4] Verifying {low_count} low-confidence candidate(s) via LLM ...", flush=True)
            promoted = verify_low_confidence_candidates(candidates)
            print(f"      -> LLM approved {promoted} item(s) for redaction.", flush=True)
        else:
            print("[2/4] No low-confidence candidates required LLM check.", flush=True)
    else:
        reason = "disabled by --no-llm" if disable_llm else "no API credentials found (using rule-based)"
        print(f"[2/4] LLM verification skipped ({reason}).", flush=True)

    tokens = get_token_usage()
    prompt_tok = tokens.get("prompt_tokens", 0)
    compl_tok = tokens.get("completion_tokens", 0)
    total_tok = tokens.get("total_tokens", 0)
    cost_usd = (prompt_tok * 2.50 / 1e6) + (compl_tok * 10.00 / 1e6)
    cost_inr = cost_usd * 84.0

    # Step 3: Write Candidate CSV
    write_csv(candidates, csv_path)
    print(f"[3/4] Saved Candidate CSV -> {csv_path.name}", flush=True)

    if scan_only:
        elapsed_total = time.time() - t0
        print(f"\n{'*'*75}", flush=True)
        print(f"COMPLETED (SCAN ONLY): {file_path.name}", flush=True)
        print(f"  Pages:          {total_pages}", flush=True)
        print(f"  Time Taken:     {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)", flush=True)
        print(f"  Candidates:     {len(candidates):,d} (high={conf_counts['high']}, med={conf_counts['medium']}, low={conf_counts['low']})", flush=True)
        print(f"  Candidate CSV:  {csv_path}", flush=True)
        print(f"{'*'*75}\n", flush=True)
        return {
            "file": file_path.name,
            "pages": total_pages,
            "candidates": len(candidates),
            "time_seconds": round(elapsed_total, 1),
            "tokens": total_tok,
            "cost_usd": round(cost_usd, 4),
            "csv_path": str(csv_path),
            "redacted_path": None,
        }

    # Step 4: Resolve Terms
    terms = resolve_terms(file_path, csv_path, [], auto=False)
    print(f"      Resolved {len(terms)} term(s) for redaction.", flush=True)

    # Step 5: Apply Redaction
    print(f"[4/4] Applying Redaction across {total_pages} page(s) (workers={resolved_workers}) ...", flush=True)
    t_red = time.time()
    stats = run(file_path, redacted_path, terms, preview=False, workers=resolved_workers)
    red_time = time.time() - t_red
    red_size_mb = redacted_path.stat().st_size / (1024 * 1024) if redacted_path.exists() else 0.0
    print(f"      Saved Redacted PDF -> {redacted_path.name} ({red_size_mb:.1f} MB in {red_time:.1f}s)", flush=True)

    if generate_preview and preview_path:
        print(f"      Generating Preview PDF -> {preview_path.name} ...", flush=True)
        run(file_path, preview_path, terms, preview=True, workers=resolved_workers)

    elapsed_total = time.time() - t0
    elapsed_min = elapsed_total / 60.0

    print(f"\n{'*'*75}", flush=True)
    print(f"COMPLETED: {file_path.name}", flush=True)
    print(f"  Pages:          {total_pages}", flush=True)
    print(f"  Time Taken:     {elapsed_total:.1f}s ({elapsed_min:.1f} min)", flush=True)
    print(f"  Redacted Boxes: {stats.get('boxes', 0):,d}", flush=True)
    if total_tok > 0:
        print(f"  Tokens Used:    {total_tok:,d} ({prompt_tok:,d} prompt, {compl_tok:,d} completion)", flush=True)
        print(f"  Cost:           ${cost_usd:.4f} USD (~Rs. {cost_inr:.2f} INR)", flush=True)
    print(f"  Candidate CSV:  {csv_path}", flush=True)
    print(f"  Redacted PDF:   {redacted_path}", flush=True)
    print(f"{'*'*75}\n", flush=True)

    return {
        "file": file_path.name,
        "pages": total_pages,
        "boxes": stats.get("boxes", 0),
        "time_seconds": round(elapsed_total, 1),
        "tokens": total_tok,
        "cost_usd": round(cost_usd, 4),
        "csv_path": str(csv_path),
        "redacted_path": str(redacted_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="All-in-one PDF Redaction Pipeline for Architectural Drawings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", help="Path to input PDF drawing file, directory of PDFs, or wildcard pattern")
    parser.add_argument("--dir", "-d", type=str, help="Path to a directory of PDF drawings to batch-process")
    parser.add_argument("--output-dir", "-o", type=str, default=None, help="Directory where outputs are saved (default: <input_dir>/redacted_output)")
    parser.add_argument("--workers", "-w", type=int, default=8, help="Number of concurrent multiprocessing workers (default: 8)")
    parser.add_argument("--preview", action="store_true", help="Also generate an annotated preview PDF (visual bounding boxes)")
    parser.add_argument("--scan-only", "--csv-only", action="store_true", help="Only scan and output the Candidate.csv (skip redaction)")
    parser.add_argument("--legacy", action="store_true", help="Use legacy multi-pass heuristic scanner instead of direct GPT-4o vision engine")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM verification; use deterministic rule-based redaction only")

    args = parser.parse_args()

    files_to_process = []
    base_input_dir = None

    def is_valid_input_pdf(p: Path) -> bool:
        name_lower = p.name.lower()
        return p.is_file() and p.suffix.lower() == ".pdf" and not (
            name_lower.endswith("_redacted.pdf")
            or name_lower.endswith("_preview.pdf")
            or name_lower.endswith("_backup.pdf")
            or "_tmp_" in name_lower
        )

    if args.dir:
        input_dir = Path(args.dir).resolve()
        if not input_dir.exists():
            print(f"Error: directory does not exist: {input_dir}")
            sys.exit(1)
        base_input_dir = input_dir
        files_to_process = sorted([p for p in input_dir.glob("*.pdf") if is_valid_input_pdf(p)])
        if not files_to_process:
            print(f"Error: no valid PDF files found in {input_dir}")
            sys.exit(1)
    elif args.input:
        in_path = Path(args.input)
        if in_path.is_dir():
            base_input_dir = in_path.resolve()
            files_to_process = sorted([p for p in base_input_dir.glob("*.pdf") if is_valid_input_pdf(p)])
            if not files_to_process:
                print(f"Error: no valid PDF files found in directory: {base_input_dir}")
                sys.exit(1)
        elif any(c in str(args.input) for c in ("*", "?")):
            import glob
            matched = [Path(p).resolve() for p in glob.glob(str(args.input))]
            files_to_process = sorted([p for p in matched if is_valid_input_pdf(p)])
            if not files_to_process:
                print(f"Error: pattern did not match any valid PDF files: {args.input}")
                sys.exit(1)
            base_input_dir = files_to_process[0].parent
        else:
            single_path = in_path.resolve()
            if not single_path.exists() and single_path.with_suffix(".pdf").exists():
                single_path = single_path.with_suffix(".pdf")
            if not single_path.exists():
                print(f"Error: file does not exist: {single_path}")
                sys.exit(1)
            files_to_process = [single_path]
            base_input_dir = single_path.parent
    else:
        parser.print_help()
        sys.exit(1)

    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    elif base_input_dir:
        out_dir = (base_input_dir / "redacted_output").resolve()
    else:
        out_dir = Path("./redacted_output").resolve()

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*75}")
    print(f"BATCH REDACTION PIPELINE")
    print(f"Total Files: {len(files_to_process)}")
    print(f"Output Dir:  {out_dir}")
    print(f"Engine:      {'Legacy Heuristic' if args.legacy else 'GPT-4o Vision + Deterministic (Standard)'}")
    print(f"Workers:     {args.workers}")
    print(f"{'='*75}\n")

    summary = []
    resolved_workers = args.workers if args.workers > 0 else 8

    if not args.legacy:
        from redact_drawings.engine.gpt4o_scanner import redact_drawing_gpt4o
        for idx, f in enumerate(files_to_process, 1):
            print(f"\n>>> [{idx}/{len(files_to_process)}] Processing drawing: {f.name} ...")
            prefix = clean_prefix(f)
            csv_path = out_dir / f"{prefix}_Candidate.csv"
            redacted_path = out_dir / f"{prefix}_redacted.pdf"
            res = redact_drawing_gpt4o(
                input_pdf=f,
                output_pdf=redacted_path,
                output_csv=csv_path,
                max_workers=resolved_workers,
            )
            summary.append(res)
    else:
        for idx, f in enumerate(files_to_process, 1):
            print(f"\n>>> [{idx}/{len(files_to_process)}] Processing drawing (legacy): {f.name} ...")
            res = process_drawing(
                file_path=f,
                out_dir=out_dir,
                workers=resolved_workers,
                generate_preview=args.preview,
                disable_llm=args.no_llm,
                scan_only=args.scan_only,
            )
            summary.append(res)

    summary_file = out_dir / "redaction_summary.json"
    with open(summary_file, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    total_pages_all = sum(s.get("pages", 0) for s in summary)
    total_time_all = sum(s.get("time_seconds", 0) for s in summary)

    print(f"\n{'#'*75}")
    print(f"BATCH REDACTION COMPLETE: {len(files_to_process)} drawing(s) processed")
    print(f"  Total Pages Redacted: {total_pages_all}")
    print(f"  Total Time:           {total_time_all:.1f}s ({total_time_all/60:.1f} min)")
    print(f"  Output Directory:     {out_dir}")
    print(f"  Summary Report:       {summary_file}")
    print(f"{'#'*75}\n")


if __name__ == "__main__":
    main()

