from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


LABELS = (
    "Supported",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Contradiction",
)

PREDICTORS = (
    "base",
    "pattern",
    "operation",
    "scaled_operation",
    "domain",
    "boundary",
    "criteria",
)

class EnsembleError(ValueError):
    """Raised when an ensemble input or configuration is invalid."""


@dataclass(frozen=True)
class EnsembleConfig:
    predictor_files: dict[str, str]
    local_predictors: tuple[str, ...]
    class_weights: dict[str, float]
    tie_order: tuple[str, ...]
    candidate_class_weights: tuple[dict[str, float], ...]


@dataclass(frozen=True)
class PredictionBundle:
    ids: tuple[str, ...]
    predictor_names: tuple[str, ...]
    by_predictor: dict[str, dict[str, list[str]]]


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EnsembleError(f"File not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise EnsembleError(f"Invalid JSON in {path}: {exc}") from exc


def positive_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EnsembleError(f"{field} must be numeric.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise EnsembleError(f"{field} must be finite and positive.")
    return number


def numeric_mapping(value: object, field: str) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set(LABELS):
        raise EnsembleError(
            f"{field} must define each of the five labels exactly once."
        )
    return {
        label: positive_number(number, f"{field}[{label!r}]")
        for label, number in value.items()
    }


def load_config(path: Path) -> EnsembleConfig:
    value = read_json(path)
    if not isinstance(value, dict):
        raise EnsembleError("The ensemble configuration must be a JSON object.")
    if "model_weights" in value:
        raise EnsembleError(
            "model_weights are not part of Class-Weighted Ensemble Inference."
        )

    required = {
        "predictors",
        "local_predictors",
        "class_weights",
        "tie_order",
        "candidate_class_weights",
        "objective",
    }
    unknown = set(value) - required
    missing = required - set(value)
    if missing or unknown:
        raise EnsembleError(
            f"Invalid configuration keys; missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}."
        )

    predictors = value["predictors"]
    if not isinstance(predictors, dict) or tuple(predictors) != PREDICTORS:
        raise EnsembleError(
            "predictors must list the seven paper predictors in the documented order."
        )
    predictor_files: dict[str, str] = {}
    for name, filename in predictors.items():
        if not isinstance(filename, str) or not filename:
            raise EnsembleError(f"predictors[{name!r}] must be a filename.")
        file_path = Path(filename)
        if file_path.name != filename or file_path.suffix.lower() != ".jsonl":
            raise EnsembleError(
                f"predictors[{name!r}] must be a JSONL filename without directories."
            )
        predictor_files[name] = filename

    class_weights = numeric_mapping(value["class_weights"], "class_weights")

    local_predictors = value["local_predictors"]
    expected_local = PREDICTORS[:5]
    if not isinstance(local_predictors, list) or tuple(local_predictors) != expected_local:
        raise EnsembleError(
            "local_predictors must list Base and the four PPA predictors in order."
        )

    tie_order = value["tie_order"]
    if (
        not isinstance(tie_order, list)
        or len(tie_order) != len(LABELS)
        or set(tie_order) != set(LABELS)
    ):
        raise EnsembleError("tie_order must contain each label exactly once.")

    candidates = value["candidate_class_weights"]
    if not isinstance(candidates, list) or not candidates:
        raise EnsembleError("candidate_class_weights must be a non-empty list.")
    parsed_candidates = tuple(
        numeric_mapping(candidate, f"candidate_class_weights[{index}]")
        for index, candidate in enumerate(candidates)
    )
    if len({tuple(candidate.items()) for candidate in parsed_candidates}) != len(
        parsed_candidates
    ):
        raise EnsembleError("candidate_class_weights contains duplicates.")
    if class_weights not in parsed_candidates:
        raise EnsembleError(
            "class_weights must be one of the disclosed candidate vectors."
        )

    if value["objective"] != "mean_macro_f1_pem":
        raise EnsembleError("objective must be 'mean_macro_f1_pem'.")

    return EnsembleConfig(
        predictor_files=predictor_files,
        local_predictors=tuple(local_predictors),
        class_weights=class_weights,
        tie_order=tuple(tie_order),
        candidate_class_weights=parsed_candidates,
    )


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise EnsembleError(
                        f"Invalid JSON in {path} on line {line_number}."
                    ) from exc
                if not isinstance(record, dict):
                    raise EnsembleError(
                        f"Each line in {path} must contain a JSON object."
                    )
                records.append(record)
    except FileNotFoundError:
        raise EnsembleError(f"File not found: {path}") from None
    if not records:
        raise EnsembleError(f"No records found in {path}.")
    return records


def validate_labels(labels: object, context: str) -> list[str]:
    if not isinstance(labels, list) or not labels:
        raise EnsembleError(f"{context}: labels must be a non-empty list.")
    for label in labels:
        if not isinstance(label, str) or label not in LABELS:
            raise EnsembleError(f"{context}: invalid label {label!r}.")
    return labels


def load_prediction_file(path: Path) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    order: list[str] = []
    indexed: dict[str, list[str]] = {}
    for line_number, record in enumerate(read_jsonl(path), start=1):
        sample_id = record.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            raise EnsembleError(f"{path}:{line_number}: id must be a non-empty string.")
        if sample_id in indexed:
            raise EnsembleError(f"{path}:{line_number}: duplicate id {sample_id!r}.")
        indexed[sample_id] = validate_labels(
            record.get("labels"), f"{path}:{line_number}"
        )
        order.append(sample_id)
    return tuple(order), indexed


def load_predictions(
    config: EnsembleConfig,
    pred_dir: Path,
    predictor_names: tuple[str, ...] = PREDICTORS,
) -> PredictionBundle:
    root = pred_dir.resolve()
    by_predictor: dict[str, dict[str, list[str]]] = {}
    reference_ids: tuple[str, ...] | None = None
    reference: dict[str, list[str]] | None = None

    for name in predictor_names:
        path = root / config.predictor_files[name]
        ids, predictions = load_prediction_file(path)
        if reference_ids is None:
            reference_ids = ids
            reference = predictions
        else:
            expected_ids = set(reference_ids)
            actual_ids = set(ids)
            if actual_ids != expected_ids:
                missing = sorted(expected_ids - actual_ids)[:5]
                extra = sorted(actual_ids - expected_ids)[:5]
                raise EnsembleError(
                    f"{name}: prediction ID set differs; missing={missing}, extra={extra}."
                )
            assert reference is not None
            for sample_id in reference_ids:
                if len(predictions[sample_id]) != len(reference[sample_id]):
                    raise EnsembleError(
                        f"{name}: sentence count differs for {sample_id!r}."
                    )
        by_predictor[name] = predictions

    assert reference_ids is not None
    return PredictionBundle(
        ids=reference_ids,
        predictor_names=predictor_names,
        by_predictor=by_predictor,
    )


def count_votes(bundle: PredictionBundle) -> list[list[Counter[str]]]:
    counts: list[list[Counter[str]]] = []
    for sample_id in bundle.ids:
        sentence_count = len(bundle.by_predictor[PREDICTORS[0]][sample_id])
        sample_counts: list[Counter[str]] = []
        for sentence_index in range(sentence_count):
            sample_counts.append(
                Counter(
                    bundle.by_predictor[name][sample_id][sentence_index]
                    for name in bundle.predictor_names
                )
            )
        counts.append(sample_counts)
    return counts


def vote(
    counts: list[list[Counter[str]]],
    weights: dict[str, float],
    tie_order: tuple[str, ...],
) -> list[list[str]]:
    predictions: list[list[str]] = []
    for sample_counts in counts:
        labels: list[str] = []
        for sentence_counts in sample_counts:
            labels.append(
                max(
                    tie_order,
                    key=lambda label: weights[label] * sentence_counts[label],
                )
            )
        predictions.append(labels)
    return predictions


def load_gold(path: Path, ids: tuple[str, ...]) -> list[list[list[str]]]:
    text = path.read_text(encoding="utf-8")
    try:
        if text.lstrip().startswith("["):
            records = json.loads(text)
            if not isinstance(records, list):
                raise EnsembleError(f"Gold file must contain records: {path}")
        else:
            records = read_jsonl(path)
    except json.JSONDecodeError as exc:
        raise EnsembleError(f"Invalid JSON in gold file {path}: {exc}") from exc

    indexed: dict[str, list[list[str]]] = {}
    for record_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise EnsembleError(
                f"{path}: gold record {record_number} is not an object."
            )
        sample_id = record.get("id")
        if not isinstance(sample_id, str) or not sample_id:
            raise EnsembleError(f"{path}: gold record {record_number} has no valid id.")
        if sample_id in indexed:
            raise EnsembleError(f"{path}: duplicate gold id {sample_id!r}.")
        sentence_labels = record.get("sentence_label")
        if not isinstance(sentence_labels, list) or not sentence_labels:
            raise EnsembleError(f"{path}: {sample_id!r} has no sentence_label list.")
        options: list[list[str]] = []
        for sentence_index, item in enumerate(sentence_labels, start=1):
            if not isinstance(item, dict):
                raise EnsembleError(
                    f"{path}: {sample_id!r} sentence {sentence_index} is invalid."
                )
            options.append(
                validate_labels(
                    item.get("types"),
                    f"{path}: {sample_id!r} sentence {sentence_index} gold types",
                )
            )
        indexed[sample_id] = options

    expected_ids = set(ids)
    actual_ids = set(indexed)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise EnsembleError(
            f"Gold/prediction ID sets differ; missing={missing}, extra={extra}."
        )
    return [indexed[sample_id] for sample_id in ids]


def evaluate(
    gold: list[list[list[str]]], predictions: list[list[str]]
) -> dict[str, object]:
    y_true: list[str] = []
    y_pred: list[str] = []
    paragraph_correct = 0

    for paragraph_index, (gold_sentences, predicted) in enumerate(
        zip(gold, predictions), start=1
    ):
        if len(gold_sentences) != len(predicted):
            raise EnsembleError(
                f"Gold/prediction sentence count differs in paragraph {paragraph_index}."
            )
        all_correct = True
        for options, label in zip(gold_sentences, predicted):
            if label in options:
                truth = label
            else:
                truth = options[0]
                all_correct = False
            y_true.append(truth)
            y_pred.append(label)
        paragraph_correct += int(all_correct)

    per_label: dict[str, float] = {}
    for label in LABELS:
        tp = sum(
            truth == label and prediction == label
            for truth, prediction in zip(y_true, y_pred)
        )
        fp = sum(
            truth != label and prediction == label
            for truth, prediction in zip(y_true, y_pred)
        )
        fn = sum(
            truth == label and prediction != label
            for truth, prediction in zip(y_true, y_pred)
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_label[label] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

    macro_f1 = sum(per_label.values()) / len(LABELS)
    pem = paragraph_correct / len(gold) if gold else 0.0
    return {
        "macro_f1": macro_f1,
        "pem": pem,
        "score": (macro_f1 + pem) / 2,
        "per_label_f1": per_label,
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_predictions(
    path: Path, ids: tuple[str, ...], predictions: list[list[str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for sample_id, labels in zip(ids, predictions):
            target.write(
                json.dumps({"id": sample_id, "labels": labels}, ensure_ascii=False)
                + "\n"
            )
    temporary.replace(path)


def run_vote(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    predictor_names = config.local_predictors if args.local_only else PREDICTORS
    bundle = load_predictions(config, args.pred_dir, predictor_names)
    weights = (
        {label: 1.0 for label in LABELS}
        if args.unweighted or args.local_only
        else config.class_weights
    )
    predictions = vote(count_votes(bundle), weights, config.tie_order)
    write_predictions(args.output, bundle.ids, predictions)
    mode = "local-only equal" if args.local_only else (
        "unweighted" if args.unweighted else "class-weighted"
    )
    print(
        f"Wrote {len(bundle.ids)} paragraphs from {len(predictor_names)} "
        f"predictors using {mode} voting to {args.output}."
    )


def run_search(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    bundle = load_predictions(config, args.pred_dir)
    counts = count_votes(bundle)
    gold = load_gold(args.gold, bundle.ids)

    candidates: list[dict[str, object]] = []
    for search_index, weights in enumerate(
        config.candidate_class_weights, start=1
    ):
        metrics = evaluate(gold, vote(counts, weights, config.tie_order))
        candidates.append(
            {
                "search_index": search_index,
                "class_weights": weights,
                "metrics": metrics,
            }
        )

    candidates.sort(
        key=lambda candidate: (
            -float(candidate["metrics"]["score"]),
            int(candidate["search_index"]),
        )
    )
    configured_metrics = evaluate(
        gold, vote(counts, config.class_weights, config.tie_order)
    )
    unweighted = {label: 1.0 for label in LABELS}
    report = {
        "method": "Class-Weighted Ensemble Inference",
        "predictors": list(PREDICTORS),
        "equal_model_votes": True,
        "objective": "(Macro-F1 + PEM) / 2",
        "tie_order": list(config.tie_order),
        "candidate_class_weights": list(config.candidate_class_weights),
        "searched": len(candidates),
        "configured_class_weights": config.class_weights,
        "configured_metrics": configured_metrics,
        "unweighted_metrics": evaluate(
            gold, vote(counts, unweighted, config.tie_order)
        ),
        "best": candidates[0],
        "top_candidates": candidates[: args.top_k],
    }
    write_json(args.report, report)
    best = candidates[0]
    print(f"Searched {len(candidates)} class-weight vectors.")
    print(json.dumps(best, ensure_ascii=False))
    print(f"Wrote search report to {args.report}.")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the seven-predictor ScienceJudge ensemble."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    vote_parser = commands.add_parser("vote", help="Produce ensemble predictions.")
    vote_parser.add_argument("--config", type=Path, required=True)
    vote_parser.add_argument("--pred-dir", type=Path, required=True)
    vote_parser.add_argument("--output", type=Path, required=True)
    vote_parser.add_argument(
        "--unweighted", action="store_true", help="Use ordinary majority voting."
    )
    vote_parser.add_argument(
        "--local-only",
        action="store_true",
        help="Use equal voting over Base and the four local PPA predictors.",
    )

    search_parser = commands.add_parser(
        "search",
        help="Evaluate the disclosed class-weight candidates on development data.",
    )
    search_parser.add_argument("--config", type=Path, required=True)
    search_parser.add_argument("--pred-dir", type=Path, required=True)
    search_parser.add_argument("--gold", type=Path, required=True)
    search_parser.add_argument("--report", type=Path, required=True)
    search_parser.add_argument("--top-k", type=int, default=10)

    args = parser.parse_args(argv)
    if args.command == "vote" and args.local_only and args.unweighted:
        parser.error("--local-only already uses equal voting; omit --unweighted.")
    if args.command == "search" and args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "vote":
            run_vote(args)
        else:
            run_search(args)
    except (EnsembleError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
