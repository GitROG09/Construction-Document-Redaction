"""Print token usage and recorded cost totals from the run ledger."""
import argparse
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Iterable


def _amounts(rows: Iterable[dict[str, str]], column: str) -> list[Decimal]:
    return [
        Decimal(row[column])
        for row in rows
        if row.get(column)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize redaction-system LLM usage from usage.csv."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).with_name("usage.csv"),
        help="Path to the usage ledger CSV",
    )
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error(f"Usage ledger does not exist: {args.csv}")

    with args.csv.open("r", newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    if not rows:
        print("No redaction runs have been recorded.")
        return 0

    print(
        f"{'Timestamp (UTC)':20} {'File':32} {'Mode':11} "
        f"{'Input':>10} {'Output':>10} {'Cost':>16} {'Status':>14}"
    )
    for row in rows:
        cost = row.get("total_cost") or "not configured"
        if row.get("total_cost") and row.get("usage_complete") == "False":
            cost = ">=" + cost
        status = row.get("status") or ("completed" if row.get("success") == "True" else "failed")
        print(
            f"{row.get('timestamp_utc', '')[:19]:20} "
            f"{row.get('file_name', '')[:32]:32} "
            f"{row.get('mode', ''):11} "
            f"{row.get('input_tokens', ''):>10} "
            f"{row.get('output_tokens', ''):>10} "
            f"{cost:>16} "
            f"{status:>14}"
        )

    input_total = sum(int(row.get("input_tokens") or 0) for row in rows)
    output_total = sum(int(row.get("output_tokens") or 0) for row in rows)
    print(f"\nRuns: {len(rows)}")
    print(f"Input tokens: {input_total}")
    print(f"Output tokens: {output_total}")
    print(f"Total tokens: {input_total + output_total}")
    print(f"API responses: {sum(int(row.get('api_calls') or 0) for row in rows)}")
    statuses = Counter(row.get("status") or ("completed" if row.get("success") == "True" else "failed") for row in rows)
    print("Run statuses: " + ", ".join(f"{name}={count}" for name, count in sorted(statuses.items())))

    priced_rows = [row for row in rows if row.get("total_cost")]
    if priced_rows:
        currencies = {row.get("currency", "") for row in priced_rows}
        for currency in sorted(currencies):
            costs = _amounts(
                (row for row in priced_rows if row.get("currency", "") == currency),
                "total_cost",
            )
            print(
                f"Recorded cost ({currency}): {sum(costs, Decimal(0))} "
                f"for {len(costs)} run(s)"
            )
        unpriced_count = len(rows) - len(priced_rows)
        if unpriced_count:
            print(f"Cost unavailable for {unpriced_count} run(s).")
    else:
        print("Recorded cost: unavailable (configure input/output rates in settings.yaml)")
    incomplete = sum(row.get("usage_complete") == "False" for row in rows)
    if incomplete:
        print(f"Warning: token usage was incomplete for {incomplete} run(s); costs are known subtotals, not full bills.")
    unreported = sum(int(row.get("unreported_api_calls") or 0) for row in rows)
    if unreported:
        print(f"Warning: {unreported} API attempt(s) have no usage response; reconcile unknown charges with Azure billing.")
    if statuses.get("in_progress"):
        print("Warning: in_progress means running or stopped without cleanup; only the last saved checkpoint is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
