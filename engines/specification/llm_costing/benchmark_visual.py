"""Measure the existing visual identity detector without running redaction."""
import argparse
import csv
import io
import json
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import fitz
import yaml

from spec_redaction.concurrency import atomic_write_text
from spec_redaction.detection.visual_identity import VisualIdentityDetector
from spec_redaction.ingestion.extractor import extract_text_with_coordinates
from spec_redaction.llm.client import LLMClient
from spec_redaction.llm.costing import UsageCostLedger


ROOT = Path(__file__).resolve().parents[1]


def sample_pages(page_count, limit):
    if limit is None or limit >= page_count:
        return list(range(1, page_count + 1))
    if limit == 1:
        return [1]
    return [1 + index * (page_count - 1) // (limit - 1) for index in range(limit)]


def _csv_cell(value):
    if isinstance(value, str) and value and (
        value[0] in "\t\r\n" or value.lstrip()[:1] in ("=", "+", "-", "@")
    ):
        return "'" + value
    return value


def _write_csv(path, rows):
    columns = list(dict.fromkeys(column for row in rows for column in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns or ["file_name", "page_number", "status"])
    writer.writeheader()
    writer.writerows({key: _csv_cell(value) for key, value in row.items()} for row in rows)
    atomic_write_text(path, buffer.getvalue(), newline="")


class VisualCostReport:
    def __init__(self, output_dir, pricing, plans):
        self.output_dir = output_dir
        self.plans = plans
        self.rows = {}
        self.document_errors = {}
        self.ledger = UsageCostLedger(
            str(output_dir / "pages.csv"), pricing, currency=pricing.get("currency", "USD")
        )
        self.write()

    def checkpoint(self, metadata, client, status, started, error="", regions=0):
        usage = client.usage_snapshot()
        row = self.ledger.append_run(
            input_pdf=metadata["input_pdf"], mode="visual_benchmark",
            operation=f"visual_identity_page_{metadata['page_number']}",
            deployment=client.deployment_name, api_version=client.api_version,
            usage=usage, success=status in {"completed", "cache_hit"},
            run_id=metadata["run_id"], status=status, error=error,
        )
        row.update(metadata)
        row.update(
            elapsed_seconds=round(time.perf_counter() - started, 3),
            graphic_regions=regions,
            missing_usage_responses=usage["missing_usage_responses"],
            input_per_1m_tokens=self.ledger.input_rate,
            output_per_1m_tokens=self.ledger.output_rate,
            cached_input_per_1m_tokens=self.ledger.cached_input_rate,
        )
        self.rows[row["run_id"]] = row
        self.write()

    def write(self):
        _write_csv(self.output_dir / "pages.csv", list(self.rows.values()))
        summaries = []
        for pdf, page_count, selected in self.plans:
            rows = [row for row in self.rows.values() if row["input_pdf"] == str(pdf)]
            complete = [row for row in rows if row["status"] in {"completed", "cache_hit"}]
            measured = [row for row in complete if row["api_attempts"] > 0
                        and row["usage_complete"] and row["pricing_configured"]]
            mean = (sum((Decimal(row["total_cost"]) for row in measured), Decimal(0))
                    / len(measured)) if measured else None
            known_costs = [Decimal(row["total_cost"]) for row in rows if row["total_cost"] != ""]
            status, error = self.document_errors.get(str(pdf), ("", ""))
            if not status:
                status = ("interrupted" if any(row["status"] == "interrupted" for row in rows)
                          else "failed" if any(row["status"] == "failed" for row in rows)
                          else "completed" if len(complete) == len(selected)
                          else "in_progress" if rows else "pending")
            summaries.append({
                "input_pdf": str(pdf), "file_name": pdf.name, "status": status,
                "pdf_pages": page_count, "selected_pages": len(selected),
                "pages_started": len(rows), "pages_completed": len(complete),
                "pages_failed": sum(row["status"] == "failed" for row in rows),
                "cache_hit_pages": sum(row["status"] == "cache_hit" for row in rows),
                "api_attempts": sum(row["api_attempts"] for row in rows),
                "api_calls": sum(row["api_calls"] for row in rows),
                "input_tokens": sum(row["input_tokens"] for row in rows),
                "output_tokens": sum(row["output_tokens"] for row in rows),
                "cached_input_tokens": sum(row["cached_input_tokens"] for row in rows),
                "unreported_api_calls": sum(row["unreported_api_calls"] for row in rows),
                "usage_complete": bool(rows) and all(row["usage_complete"] for row in rows),
                "currency": self.ledger.currency,
                "known_total_cost": self.ledger._format_cost(sum(known_costs, Decimal(0))) if known_costs else "",
                "fresh_measured_pages": len(measured),
                "mean_fresh_page_cost": self.ledger._format_cost(mean),
                "estimated_full_pdf_one_pass": self.ledger._format_cost(mean * page_count if mean is not None else None),
                "estimated_full_pdf_two_pass": self.ledger._format_cost(mean * page_count * 2 if mean is not None else None),
                "error": error,
            })
        _write_csv(self.output_dir / "summary.csv", summaries)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be at least 1; use --all-pages for a full PDF.")
    return number


def _plans(inputs, limit):
    files = []
    for supplied in inputs:
        if supplied.is_dir():
            matches = sorted((path for path in supplied.iterdir()
                              if path.is_file() and path.suffix.lower() == ".pdf"), key=lambda path: str(path).lower())
            if not matches:
                raise ValueError(f"No PDFs found directly inside: {supplied}")
            files.extend(matches)
        elif supplied.is_file() and supplied.suffix.lower() == ".pdf":
            files.append(supplied)
        else:
            raise ValueError(f"Not a PDF or PDF directory: {supplied}")
    plans = []
    for pdf in dict.fromkeys(path.resolve() for path in files):
        with fitz.open(pdf) as document:
            if document.needs_pass or not len(document):
                raise ValueError(f"PDF is encrypted or has no pages: {pdf}")
            plans.append((pdf, len(document), sample_pages(len(document), limit)))
    return plans


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="PDF files or directories (not recursive).")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--max-pages", type=_positive_int, default=5, help="Evenly spaced sample per PDF, including first/last; default: 5.")
    sampling.add_argument("--all-pages", action="store_true", help="Review every page; can incur substantial Azure charges.")
    parser.add_argument("--execute", action="store_true", help="Make billable Azure calls. Without this flag, only preview the plan.")
    parser.add_argument("--use-cache", action="store_true", help="Allow isolated benchmark-cache reuse; off by default for fresh measurements.")
    parser.add_argument("--output-dir", type=Path, help="New report directory; existing directories are never overwritten.")
    args = parser.parse_args(argv)
    try:
        with (args.config_dir / "settings.yaml").open(encoding="utf-8") as settings_file:
            settings = yaml.safe_load(settings_file)
        pricing = settings["llm"].get("pricing") or {}
        plans = _plans(args.input, None if args.all_pages else args.max_pages)
        report_root = Path(settings.get("paths", {}).get("reports_dir", "data/reports"))
        if not report_root.is_absolute():
            report_root = args.config_dir.resolve().parent / report_root
        benchmark_root = report_root / "visual_costing"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = args.output_dir or benchmark_root / f"{stamp}_{uuid.uuid4().hex[:8]}"
        UsageCostLedger(str(output_dir / "pages.csv"), pricing)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print("Visual identity review only; this does not redact PDFs or measure text-detection costs.")
    print(f"Configured rates per 1M tokens ({pricing.get('currency', 'USD')}): "
          f"input={pricing.get('input_per_1m_tokens')}, output={pricing.get('output_per_1m_tokens')}, "
          f"cached_input={pricing.get('cached_input_per_1m_tokens')}")
    for pdf, count, selected in plans:
        print(f"{pdf.name}: {len(selected)}/{count} pages; selected: {', '.join(map(str, selected))}")
    print(f"Planned page reviews: {sum(len(selected) for _, _, selected in plans)}; corrections may require extra calls.")
    if not args.execute:
        print("Preview only. Add --execute to send these pages to Azure and write CSV reports (billable).")
        return 0
    try:
        if output_dir.exists():
            raise ValueError(f"Report directory already exists; choose a new one: {output_dir}")
        client = LLMClient(settings["llm"])
        output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = VisualCostReport(output_dir, pricing, plans)
    cache_dir = benchmark_root / "cache" if args.use_cache else output_dir / "cache"
    detector = VisualIdentityDetector(client, str(cache_dir), cache_enabled=args.use_cache)
    ocr_enabled = settings.get("detection", {}).get("ocr_identity_images", True)
    previous_callback = getattr(client, "usage_callback", None)
    failed = False
    print(f"CSV reports: {output_dir}")
    try:
        for pdf, count, selected in plans:
            try:
                print(f"Preparing local text/OCR context: {pdf.name}", flush=True)
                document = extract_text_with_coordinates(str(pdf), ocr_identity_images=ocr_enabled)
            except Exception as exc:
                report.document_errors[str(pdf)] = ("failed", str(exc))
                report.write()
                failed = True
                continue
            with fitz.open(pdf) as source:
                for number in selected:
                    page = source[number - 1]
                    client.reset_usage()
                    metadata = {
                        "run_id": str(uuid.uuid4()), "input_pdf": str(pdf),
                        "page_number": number, "pdf_page_count": count,
                        "selected_page_count": len(selected),
                        "native_words": len(page.get_text("words")),
                        "embedded_images": len(page.get_image_info()),
                        "vector_drawings": len(page.get_drawings()),
                        "annotations": sum(1 for _ in page.annots() or []),
                        "cache_enabled": args.use_cache, "ocr_identity_images": ocr_enabled,
                    }
                    started = time.perf_counter()
                    status, error, regions = "in_progress", "", 0
                    client.usage_callback = lambda: report.checkpoint(metadata, client, "in_progress", started)
                    report.checkpoint(metadata, client, status, started)
                    try:
                        result = detector.detect(str(pdf), document, page_numbers=[number])
                        regions = len(result["findings"])
                        if result["success"]:
                            status = "cache_hit" if client.usage_snapshot()["api_attempts"] == 0 else "completed"
                        else:
                            status, error = "failed", json.dumps(result["failures"], ensure_ascii=True)
                            failed = True
                    except KeyboardInterrupt:
                        status, error = "interrupted", "Interrupted during page review; usage may be incomplete."
                        raise
                    except Exception as exc:
                        status, error = "failed", str(exc)
                        failed = True
                    finally:
                        client.usage_callback = previous_callback
                        report.checkpoint(metadata, client, status, started, error, regions)
                    row = report.rows[metadata["run_id"]]
                    relation = "=" if row["usage_complete"] else ">="
                    print(f"{pdf.name} page {number}: {status}; known cost{relation}"
                          f"{row['total_cost'] or 'unpriced'} {report.ledger.currency}", flush=True)
    except KeyboardInterrupt:
        report.document_errors[str(pdf)] = ("interrupted", "Stopped by user; see saved page checkpoints.")
        report.write()
        print(f"Interrupted. Partial CSV reports retained in: {output_dir}")
        return 130
    finally:
        client.usage_callback = previous_callback
    print(f"Per-page measurements: {output_dir / 'pages.csv'}")
    print(f"Per-PDF averages and projections: {output_dir / 'summary.csv'}")
    print("Two-pass projections are sample mean x PDF pages x 2, not a measured redaction bill.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())