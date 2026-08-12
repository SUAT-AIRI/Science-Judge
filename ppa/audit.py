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
QUALITY_OUTCOMES = (
    "clearly_valid",
    "boundary_ambiguous",
    "recommended_removal",
)
DECISION_ALIASES = {
    "clearly_valid": "clearly_valid",
    "clearly valid": "clearly_valid",
    "valid": "clearly_valid",
    "boundary_ambiguous": "boundary_ambiguous",
    "boundary ambiguous": "boundary_ambiguous",
    "ambiguous": "boundary_ambiguous",
    "recommended_removal": "recommended_removal",
    "recommended removal": "recommended_removal",
    "remove": "recommended_removal",
}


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
            stratum_value = metadata.get(args.stratify_by)
            if not isinstance(stratum_value, str) or not stratum_value:
                raise AuditError(
                    f"Missing {args.stratify_by!r} audit metadata in {path}."
                )
            strata[(strategy, stratum_value)].append(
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


def parse_decision(value: str, context: str) -> str | None:
    normalized = value.strip().lower().replace("-", "_")
    if not normalized:
        return None
    outcome = DECISION_ALIASES.get(normalized)
    if outcome is None:
        choices = ", ".join(QUALITY_OUTCOMES)
        raise AuditError(f"{context} must be one of: {choices}.")
    return outcome


def run_summarize(args: argparse.Namespace) -> None:
    with args.input.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise AuditError("Audit CSV does not contain the required columns.")
        rows = list(reader)
    if not rows:
        raise AuditError("Audit CSV contains no rows.")

    criterion_complete = []
    outcome_rows = []
    for row_number, row in enumerate(rows, start=2):
        values = {
            field: parse_boolean(row[field], f"row {row_number} {field}")
            for field in BOOLEAN_FIELDS
        }
        if all(value is not None for value in values.values()):
            criterion_complete.append((row, values))
        elif any(value is not None for value in values.values()):
            raise AuditError(
                f"row {row_number} must fill all three optional criterion fields or none."
            )
        outcome = parse_decision(row["decision"], f"row {row_number} decision")
        if outcome is not None:
            outcome_rows.append((row, outcome))

    totals = len(criterion_complete)
    criteria = {
        field: {
            "passed": sum(bool(values[field]) for _, values in criterion_complete),
            "audited": totals,
        }
        for field in BOOLEAN_FIELDS
    }
    for value in criteria.values():
        value["rate"] = percentage(value["passed"], value["audited"])

    all_three = sum(all(values.values()) for _, values in criterion_complete)
    by_stratum: dict[str, Counter] = defaultdict(Counter)
    for row, values in criterion_complete:
        key = f"{row['strategy']} / {row['target_label']}"
        by_stratum[key]["audited"] += 1
        by_stratum[key]["all_three"] += int(all(values.values()))

    outcome_counts = Counter(outcome for _, outcome in outcome_rows)
    outcomes_by_operation: dict[str, Counter] = defaultdict(Counter)
    for row, outcome in outcome_rows:
        operation = row["operation"].strip() or "unspecified"
        outcomes_by_operation[operation][outcome] += 1

    report = {
        "rows": len(rows),
        "quality_outcome_rows": len(outcome_rows),
        "quality_outcomes": {
            outcome: {
                "count": outcome_counts[outcome],
                "rate": percentage(outcome_counts[outcome], len(outcome_rows)),
            }
            for outcome in QUALITY_OUTCOMES
        },
        "quality_outcomes_by_operation": {
            operation: {
                outcome: counts[outcome] for outcome in QUALITY_OUTCOMES
            }
            for operation, counts in sorted(outcomes_by_operation.items())
        },
        "criterion_complete_rows": totals,
        "criterion_incomplete_rows": len(rows) - totals,
        "criteria": criteria,
        "all_three": {
            "passed": all_three,
            "audited": totals,
            "rate": percentage(all_three, totals),
        },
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
    sample.add_argument(
        "--stratify-by",
        choices=("target_label", "operation", "pattern"),
        default="target_label",
    )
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
