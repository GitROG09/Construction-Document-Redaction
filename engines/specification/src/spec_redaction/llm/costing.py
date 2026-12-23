"""Persist per-operation LLM token usage and cost checkpoints."""
import csv
import io
import logging
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Optional
from ..concurrency import atomic_write_text, file_state_lock, shared_state_lock

logger = logging.getLogger(__name__)

_CSV_LOCK = threading.Lock()
_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "operation",
    "file_name",
    "file_size_bytes",
    "mode",
    "deployment",
    "api_version",
    "api_calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "usage_complete",
    "input_cost",
    "output_cost",
    "total_cost",
    "currency",
    "pricing_configured",
    "success",
    "status",
    "updated_at_utc",
    "api_attempts",
    "unreported_api_calls",
    "error",
]


class UsageCostLedger:
    """Write actual API-reported token counts and rate-based cost estimates."""

    def __init__(
        self,
        csv_path: str,
        pricing: Optional[Dict[str, Any]],
        currency: str = "USD",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.currency = currency
        pricing = pricing or {}
        self.input_rate = self._parse_rate(
            pricing.get("input_per_1m_tokens"), "input_per_1m_tokens"
        )
        self.output_rate = self._parse_rate(
            pricing.get("output_per_1m_tokens"), "output_per_1m_tokens"
        )
        self.cached_input_rate = self._parse_rate(
            pricing.get("cached_input_per_1m_tokens"),
            "cached_input_per_1m_tokens",
        )

    @staticmethod
    def _parse_rate(value: Any, name: str) -> Optional[Decimal]:
        if value is None or value == "":
            return None
        try:
            rate = Decimal(str(value))
        except (InvalidOperation, ValueError):
            raise ValueError(f"Invalid LLM pricing rate {name}: {value!r}") from None
        if not rate.is_finite() or rate < 0:
            raise ValueError(f"LLM pricing rate {name} must be a finite non-negative number")
        return rate

    def append_run(
        self,
        *,
        input_pdf: str,
        mode: str,
        operation: str,
        deployment: str,
        api_version: str,
        usage: Dict[str, int],
        success: bool,
        run_id: Optional[str] = None,
        status: Optional[str] = None,
        error: str = "",
    ) -> Dict[str, Any]:
        input_path = Path(input_pdf)
        try:
            file_size = input_path.stat().st_size
        except OSError:
            file_size = ""
        input_tokens = usage["input_tokens"]
        output_tokens = usage["output_tokens"]
        cached_tokens = min(usage["cached_input_tokens"], input_tokens)
        unreported = usage.get("unreported_api_calls", 0)
        usage_complete = usage["missing_usage_responses"] == 0 and unreported == 0
        pricing_configured = (
            self.input_rate is not None and self.output_rate is not None
        )

        input_cost: Optional[Decimal] = None
        output_cost: Optional[Decimal] = None
        total_cost: Optional[Decimal] = None
        if pricing_configured:
            assert self.input_rate is not None
            assert self.output_rate is not None
            uncached_tokens = input_tokens - cached_tokens
            cached_rate = (
                self.cached_input_rate
                if self.cached_input_rate is not None
                else self.input_rate
            )
            input_cost = (
                Decimal(uncached_tokens) * self.input_rate
                + Decimal(cached_tokens) * cached_rate
            ) / Decimal(1_000_000)
            output_cost = (
                Decimal(output_tokens) * self.output_rate / Decimal(1_000_000)
            )
            total_cost = input_cost + output_cost

        row = {
            "run_id": run_id or str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "operation": operation,
            "file_name": input_path.name,
            "file_size_bytes": file_size,
            "mode": mode,
            "deployment": deployment,
            "api_version": api_version,
            "api_calls": usage["api_calls"],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cached_input_tokens": cached_tokens,
            "usage_complete": usage_complete,
            "input_cost": self._format_cost(input_cost),
            "output_cost": self._format_cost(output_cost),
            "total_cost": self._format_cost(total_cost),
            "currency": self.currency,
            "pricing_configured": pricing_configured,
            "success": success,
            "status": status or ("completed" if success else "failed"),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "api_attempts": usage.get("api_attempts", usage["api_calls"]),
            "unreported_api_calls": unreported,
            "error": error,
        }

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with _CSV_LOCK, shared_state_lock(), file_state_lock(self.csv_path.with_suffix(self.csv_path.suffix + ".lock")):
            rows = []
            columns = list(_COLUMNS)
            if self.csv_path.exists() and self.csv_path.stat().st_size:
                with self.csv_path.open(newline="", encoding="utf-8") as csv_file:
                    reader = csv.DictReader(csv_file)
                    columns.extend(name for name in reader.fieldnames or [] if name not in columns)
                    rows = list(reader)
            for index, previous in enumerate(rows):
                if previous.get("run_id") == row["run_id"]:
                    row["timestamp_utc"] = previous["timestamp_utc"]
                    rows[index] = {**previous, **row}
                    break
            else:
                rows.append(row)
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            atomic_write_text(self.csv_path, buffer.getvalue())
        logger.info(
            "LLM usage checkpoint %s (%s) for %s: %d input, %d output tokens; cost=%s; complete=%s",
            row["run_id"],
            row["status"],
            input_path.name,
            input_tokens,
            output_tokens,
            row["total_cost"] or "not configured",
            usage_complete,
        )
        return row

    @staticmethod
    def _format_cost(cost: Optional[Decimal]) -> str:
        return "" if cost is None else f"{cost:.10f}".rstrip("0").rstrip(".")
