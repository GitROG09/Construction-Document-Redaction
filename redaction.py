#!/usr/bin/env python3
"""Route construction PDFs to the bundled specification or drawing engine."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent
SPEC_ROOT = ROOT / "engines" / "specification"
DRAWING_ROOT = ROOT / "engines" / "drawings"


def engine_command(root: Path, module: str, *args: str) -> list[str]:
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        raise FileNotFoundError(f"Engine interpreter not found: {python}. Follow setup in README.md.")
    return [str(python), "-m", module, *map(str, args)]


def execute(root: Path, command: list[str]) -> int:
    print(f"\nRunning engine in {root}", flush=True)
    env = os.environ.copy()
    paths = [root]
    if root == SPEC_ROOT:
        paths.insert(0, root / "src")
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    return subprocess.run(command, cwd=root, env=env, check=False).returncode


def input_files(path: Path) -> list[Path]:
    path = path.resolve()
    if path.is_file() and path.suffix.lower() == ".pdf":
        return [path]
    if path.is_dir():
        files = sorted(
            (p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda p: p.name.casefold(),
        )
        if files:
            stems = [p.stem.casefold() for p in files]
            if len(stems) != len(set(stems)):
                raise ValueError("Input PDFs have colliding output names")
            return files
        raise ValueError(f"No PDF files found in {path}")
    raise ValueError(f"Input must be an existing PDF or directory: {path}")


def source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def review_paths(directory: Path, pdf: Path) -> tuple[Path, Path]:
    return (
        directory / f"{pdf.stem}_candidates.csv",
        directory / f"{pdf.stem}_candidates.source.json",
    )


def scan_drawing(pdf: Path, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path, manifest = review_paths(directory, pdf)
    if csv_path.exists() or manifest.exists():
        raise FileExistsError(f"Candidate report or source record already exists for {pdf.name}")
    before = source_hash(pdf)
    command = engine_command(
        DRAWING_ROOT, "redact_drawings", "scan", str(pdf), "-o", str(csv_path), "--no-llm"
    )
    if execute(DRAWING_ROOT, command) != 0:
        raise RuntimeError(f"Drawing scan failed for {pdf.name}; inspect any partial candidate report")
    if not csv_path.is_file():
        raise RuntimeError(f"Drawing scan did not create {csv_path}")
    if source_hash(pdf) != before:
        raise RuntimeError(f"Source changed during scan: {pdf}")
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump({"source_sha256": before}, stream, indent=2)
    print(f"Sensitive candidate report: {csv_path}")
    return csv_path


def reviewed_drawing(pdf: Path, directory: Path) -> Path:
    csv_path, manifest = review_paths(directory, pdf)
    if not csv_path.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"Missing candidate report or source record for {pdf.name} in {directory}")
    with manifest.open(encoding="utf-8") as stream:
        record = json.load(stream)
    if record.get("source_sha256") != source_hash(pdf):
        raise ValueError(f"Source PDF does not match the reviewed scan: {pdf}")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"DECISION", "TEXT"}.issubset(reader.fieldnames):
            raise ValueError(f"Invalid candidate report columns: {csv_path}")
        for line, row in enumerate(reader, 2):
            if (row.get("DECISION") or "").strip().lower() not in {"redact", "keep"}:
                raise ValueError(
                    f"{csv_path}, line {line}: decide 'redact' or 'keep' before applying review"
                )
            if not (row.get("TEXT") or "").strip():
                raise ValueError(f"{csv_path}, line {line}: candidate text is empty")
    return csv_path


def apply_drawing(pdf: Path, output: Path, csv_path: Path, workers: int) -> bool:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output}")
    quarantine = output.parent / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    staged = quarantine / f"{output.stem}_{uuid.uuid4().hex}.pdf"
    before = source_hash(pdf)
    command = engine_command(
        DRAWING_ROOT, "redact_drawings", "redact", str(pdf), "-o", str(staged),
        "-r", str(csv_path), "-j", str(workers), "--no-llm",
    )
    try:
        code = execute(DRAWING_ROOT, command)
    except OSError:
        if staged.exists():
            print(f"Unverified drawing remains quarantined: {staged}", file=sys.stderr)
        raise
    if code != 0 or not staged.is_file():
        print(
            f"Drawing failed verification or processing; "
            f"{'quarantined at ' + str(staged) if staged.exists() else 'no output was created'}",
            file=sys.stderr,
        )
        return False
    preservation_command = [
        command[0], str(Path(__file__).with_name("drawing_preservation.py")),
        str(pdf), str(staged), str(csv_path),
    ]
    if execute(DRAWING_ROOT, preservation_command) != 0 or source_hash(pdf) != before:
        print(f"Drawing preservation check failed or source changed; quarantined at {staged}", file=sys.stderr)
        return False
    # A hard link publishes exactly the verified bytes without overwriting an existing file.
    try:
        os.link(staged, output)
    except OSError as exc:
        raise RuntimeError(f"Could not release verified output; it remains at {staged}: {exc}") from exc
    staged.unlink()
    print(f"Verified drawing output: {output}")
    return True


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Route PDF specifications and drawings to their respective redaction engines."
    )
    commands = root.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("specification", help="Run the specification workflow")
    spec.add_argument("input", type=Path, help="PDF or directory of PDFs")
    spec.add_argument("-o", "--output-dir", type=Path, required=True)
    spec.add_argument("--mode", choices=("hitl", "autonomous"), default="hitl")
    spec.add_argument("--blackout", action="store_true", help="Autonomous mode only")
    spec.add_argument("--visual-llm", action="store_true", help="Enable Azure visual review")

    scan = commands.add_parser("drawing-scan", help="Prepare drawing candidate CSVs for review")
    scan.add_argument("input", type=Path, help="PDF or directory of PDFs")
    scan.add_argument("-o", "--output-dir", type=Path, required=True)

    drawing = commands.add_parser("drawing", help="Redact and verify drawings")
    drawing.add_argument("input", type=Path, help="PDF or directory of PDFs")
    drawing.add_argument("-o", "--output-dir", type=Path, required=True)
    drawing.add_argument("--review-dir", type=Path, help="Apply completed drawing-scan reviews")
    drawing.add_argument("--workers", type=int, default=1, help="Parallel page workers (default: 1)")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "specification" and args.blackout and args.mode != "autonomous":
        raise ValueError("--blackout requires --mode autonomous")
    if args.command == "drawing" and args.workers < 1:
        raise ValueError("--workers must be at least 1")
    files = input_files(args.input)
    out_dir = args.output_dir.resolve()
    if args.input.is_dir() and out_dir == args.input.resolve():
        raise ValueError("Use a separate output directory for directory input")
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for pdf in files:
        try:
            if args.command == "drawing-scan":
                scan_drawing(pdf, out_dir)
            elif args.command == "drawing":
                output = out_dir / f"{pdf.stem}_redacted.pdf"
                if output.resolve() == pdf or output.exists():
                    raise FileExistsError(f"Refusing to overwrite input or output: {output}")
                if args.review_dir:
                    candidates = reviewed_drawing(pdf, args.review_dir.resolve())
                else:
                    candidates = scan_drawing(pdf, out_dir / "candidates")
                    print("Autonomous drawing mode excludes candidates marked 'review'; inspect the report.")
                failures += not apply_drawing(pdf, output, candidates, args.workers)
            else:
                output = out_dir / f"{pdf.stem}_redacted.pdf"
                if output.resolve() == pdf or output.exists():
                    raise FileExistsError(f"Refusing to overwrite input or output: {output}")
                command = engine_command(
                    SPEC_ROOT, "spec_redaction.cli", "redact", str(pdf), str(output),
                    "--mode", args.mode, "--config-dir", str(SPEC_ROOT / "configs"),
                )
                if args.blackout:
                    command.extend(["--redact", "blackout"])
                if args.visual_llm:
                    command.extend(["--visual-llm", "on"])
                failures += execute(SPEC_ROOT, command) != 0
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            print(f"Failed {pdf.name}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2)
