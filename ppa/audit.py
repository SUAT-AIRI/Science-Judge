from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


FIELDS = (
    "audit_id",
    "strategy",
    "source_id",
    "sentence_index",
    "target_label",
    "operation",
    "pattern",
    "designated_label_correct",
    "non_target_content_preserved",
    "no_additional_error",
    "decision",
    "notes",
)
BOOLEAN_FIELDS = (
    "designated_label_correct",
    "non_target_content_preserved",
    "no_additional_error",
)


class AuditError(ValueError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"Invalid JSON at {path}:{line_number}.") from exc
            if not isinstance(row, dict):
                raise AuditError(f"Expected an object at {path}:{line_number}.")
            rows.append(row)
    if not rows:
        raise AuditError(f"No records found in {path}.")
    return rows


def augmentation(row: dict) -> dict:
    value = row.get("ppa_augmentation") or row.get("api_augmentation")
    if not isinstance(value, dict):
        raise AuditError("An accepted row has no augmentation metadata.")
    return value


def parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise AuditError("--input must use STRATEGY=PATH syntax.")
    strategy, path = value.split("=", 1)
    if not strategy.strip() or not path.strip():
        raise AuditError("--input must use non-empty STRATEGY=PATH syntax.")
    return strategy.strip(), Path(path)


def audit_id(strategy: str, metadata: dict) -> str:
    values = (
        strategy,
        str(metadata.get("source_id", "")),
        str(metadata.get("sentence_index", "")),
        str(metadata.get("target_label", "")),
        str(metadata.get("pattern", "")),
        str(metadata.get("operation", "")),
        str(metadata.get("new_sentence", "")),
    )
    return hashlib.sha256("\x1f".join(values).encode("utf-8")).hexdigest()[:16]


def run_sample(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    seen_ids = set()

    for value in args.input:
        strategy, path = parse_input(value)
        for row in read_jsonl(path):
            metadata = augmentation(row)
            target_label = metadata.get("target_label")
            source_id = metadata.get("source_id")
            if not isinstance(target_label, str) or source_id is None:
                raise AuditError(f"Missing audit metadata in {path}.")
            identifier = audit_id(strategy, metadata)
            if identifier in seen_ids:
                continue
            seen_ids.add(identifier)
            strata[(strategy, target_label)].append(
                {
                    "audit_id": identifier,
                    "strategy": strategy,
                    "source_id": str(source_id),
                    "sentence_index": str(metadata.get("sentence_index", "")),
                    "target_label": target_label,
                    "operation": str(metadata.get("operation", "")),
                    "pattern": str(metadata.get("pattern", "")),
                    "designated_label_correct": "",
                    "non_target_content_preserved": "",
                    "no_additional_error": "",
                    "decision": "",
                    "notes": "",
                }
            )

    selected = []
    for key in sorted(strata):
        rows = strata[key]
        rng.shuffle(rows)
        selected.extend(rows[: args.per_stratum])
    if not selected:
        raise AuditError("No audit rows were selected.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Wrote {len(selected)} rows across {len(strata)} strata to {args.output}.")


def parse_boolean(value: str, context: str) -> bool | None:
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise AuditError(f"{context} must be yes/no, true/false, or 1/0.")


def percentage(successes: int, total: int) -> float | None:
    return successes / total if total else None


def run_summarize(args: argparse.Namespace) -> None:
    with args.input.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise AuditError("Audit CSV does not contain the required columns.")
        rows = list(reader)
    if not rows:
        raise AuditError("Audit CSV contains no rows.")

    complete = []
    incomplete = 0
    for row_number, row in enumerate(rows, start=2):
        values = {
            field: parse_boolean(row[field], f"row {row_number} {field}")
            for field in BOOLEAN_FIELDS
        }
        if any(value is None for value in values.values()):
            incomplete += 1
            continue
        complete.append((row, values))

    totals = len(complete)
    criteria = {
        field: {
            "passed": sum(bool(values[field]) for _, values in complete),
            "audited": totals,
        }
        for field in BOOLEAN_FIELDS
    }
    for value in criteria.values():
        value["rate"] = percentage(value["passed"], value["audited"])

    all_three = sum(all(values.values()) for _, values in complete)
    by_stratum: dict[str, Counter] = defaultdict(Counter)
    for row, values in complete:
        key = f"{row['strategy']} / {row['target_label']}"
        by_stratum[key]["audited"] += 1
        by_stratum[key]["all_three"] += int(all(values.values()))

    report = {
        "rows": len(rows),
        "complete_rows": totals,
        "incomplete_rows": incomplete,
        "criteria": criteria,
        "all_three": {
            "passed": all_three,
            "audited": totals,
            "rate": percentage(all_three, totals),
        },
        "decision_counts": dict(
            Counter(
                row["decision"].strip().lower() or "unspecified"
                for row, _ in complete
            )
        ),
        "all_three_by_stratum": {
            key: {
                "passed": counts["all_three"],
                "audited": counts["audited"],
                "rate": percentage(counts["all_three"], counts["audited"]),
            }
            for key, counts in sorted(by_stratum.items())
        },
        "agreement": None,
        "agreement_note": "Single-author audit; inter-annotator agreement is not applicable.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and summarize a local single-author PPA audit."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample")
    sample.add_argument(
        "--input", action="append", required=True, metavar="STRATEGY=PATH"
    )
    sample.add_argument("--per-stratum", type=int, required=True)
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--output", type=Path, required=True)

    summarize = commands.add_parser("summarize")
    summarize.add_argument("--input", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "sample" and args.per_stratum < 1:
        parser.error("--per-stratum must be at least 1.")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.command == "sample":
            run_sample(args)
        else:
            run_summarize(args)
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
