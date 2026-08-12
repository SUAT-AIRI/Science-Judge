from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ensemble import EnsembleError, evaluate, load_gold, load_prediction_file


@dataclass(frozen=True)
class Comparison:
    name: str
    system_a: Path
    system_b: Path


def parse_comparison(value: str) -> Comparison:
    parts = value.split("=", 1)
    if len(parts) != 2 or not parts[0].strip():
        raise argparse.ArgumentTypeError(
            "comparison must use NAME=SYSTEM_A.jsonl,SYSTEM_B.jsonl"
        )
    paths = parts[1].split(",", 1)
    if len(paths) != 2 or not all(path.strip() for path in paths):
        raise argparse.ArgumentTypeError(
            "comparison must contain two comma-separated prediction files"
        )
    return Comparison(
        name=parts[0].strip(),
        system_a=Path(paths[0].strip()),
        system_b=Path(paths[1].strip()),
    )


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty list")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def subset(items: list, indices: list[int]) -> list:
    return [items[index] for index in indices]


def score_delta(gold: list, system_a: list, system_b: list) -> float:
    return float(evaluate(gold, system_a)["score"]) - float(
        evaluate(gold, system_b)["score"]
    )


def load_pair(comparison: Comparison, gold_path: Path) -> tuple[list, list, list]:
    ids_a, indexed_a = load_prediction_file(comparison.system_a)
    ids_b, indexed_b = load_prediction_file(comparison.system_b)
    if set(ids_a) != set(ids_b):
        raise EnsembleError(
            f"{comparison.name}: prediction files contain different paragraph IDs"
        )

    predictions_a = [indexed_a[sample_id] for sample_id in ids_a]
    predictions_b = [indexed_b[sample_id] for sample_id in ids_a]
    for sample_id, labels_a, labels_b in zip(ids_a, predictions_a, predictions_b):
        if len(labels_a) != len(labels_b):
            raise EnsembleError(
                f"{comparison.name}: sentence count differs for {sample_id!r}"
            )
    gold = load_gold(gold_path, ids_a)
    return gold, predictions_a, predictions_b


def analyze_pair(
    comparison: Comparison,
    gold_path: Path,
    samples: int,
    seed: int,
) -> dict[str, object]:
    gold, predictions_a, predictions_b = load_pair(comparison, gold_path)
    paragraph_count = len(gold)
    rng = random.Random(seed)

    metrics_a = evaluate(gold, predictions_a)
    metrics_b = evaluate(gold, predictions_b)
    observed = float(metrics_a["score"]) - float(metrics_b["score"])

    bootstrap_deltas: list[float] = []
    for _ in range(samples):
        indices = [rng.randrange(paragraph_count) for _ in range(paragraph_count)]
        bootstrap_deltas.append(
            score_delta(
                subset(gold, indices),
                subset(predictions_a, indices),
                subset(predictions_b, indices),
            )
        )

    extreme = 0
    for _ in range(samples):
        randomized_a: list = []
        randomized_b: list = []
        for labels_a, labels_b in zip(predictions_a, predictions_b):
            if rng.random() < 0.5:
                randomized_a.append(labels_b)
                randomized_b.append(labels_a)
            else:
                randomized_a.append(labels_a)
                randomized_b.append(labels_b)
        randomized_delta = score_delta(gold, randomized_a, randomized_b)
        extreme += int(abs(randomized_delta) >= abs(observed))

    return {
        "name": comparison.name,
        "system_a": str(comparison.system_a),
        "system_b": str(comparison.system_b),
        "paragraphs": paragraph_count,
        "system_a_metrics": metrics_a,
        "system_b_metrics": metrics_b,
        "observed_score_delta": observed,
        "bootstrap_95_ci": [
            percentile(bootstrap_deltas, 0.025),
            percentile(bootstrap_deltas, 0.975),
        ],
        "bootstrap_probability_positive": sum(
            delta > 0 for delta in bootstrap_deltas
        )
        / samples,
        "paired_randomization_p_two_sided": (extreme + 1) / (samples + 1),
    }


def add_holm_adjustment(results: list[dict[str, object]]) -> None:
    ordered = sorted(
        enumerate(results),
        key=lambda item: float(item[1]["paired_randomization_p_two_sided"]),
    )
    running = 0.0
    count = len(ordered)
    for rank, (original_index, result) in enumerate(ordered):
        raw = float(result["paired_randomization_p_two_sided"])
        adjusted = min(1.0, (count - rank) * raw)
        running = max(running, adjusted)
        results[original_index]["holm_adjusted_p"] = running


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run post-hoc paragraph-level paired bootstrap and randomization "
            "analyses using the official average score."
        )
    )
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument(
        "--compare",
        action="append",
        type=parse_comparison,
        required=True,
        metavar="NAME=A.jsonl,B.jsonl",
    )
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.samples < 100:
        parser.error("--samples must be at least 100")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        results = [
            analyze_pair(
                comparison,
                args.gold,
                args.samples,
                args.seed + index,
            )
            for index, comparison in enumerate(args.compare)
        ]
        add_holm_adjustment(results)
        report = {
            "analysis": "post-hoc statistical stability",
            "resampling_unit": "paragraph",
            "metric": "(Macro-F1 + PEM) / 2",
            "bootstrap_samples": args.samples,
            "randomization_samples": args.samples,
            "seed": args.seed,
            "comparisons": results,
            "interpretation_note": (
                "The development split was also used for system selection. "
                "These intervals and p-values describe post-hoc stability, "
                "not independent confirmatory significance."
            ),
        }
        write_json(args.output, report)
    except (EnsembleError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(results)} comparison(s) to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
