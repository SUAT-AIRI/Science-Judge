from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


LABELS = (
    "Supported",
    "Unsupported Entity",
    "Scope Overgeneralization",
    "Contradiction",
    "Unsupported Causal Mechanistic",
)


def read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a JSON array or JSONL records.")
    return rows


def parse_named_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use NAME=PATH.")
    return name.strip(), Path(path.strip())


def clean_json_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1]).strip()
    return stripped


def labels_from_cell(cell: object, location: str) -> list[str]:
    if isinstance(cell, str):
        labels = [cell]
    elif isinstance(cell, list):
        labels = cell
    else:
        raise ValueError(f"{location} has no string or list label.")
    if not labels or not all(isinstance(label, str) for label in labels):
        raise ValueError(f"{location} has an empty or malformed label list.")
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:
        raise ValueError(f"{location} contains unknown labels: {unknown}")
    return labels


def task_labels(row: dict, row_index: int) -> list[list[str]] | None:
    sentences = row.get("sentence_label")
    if sentences is None:
        return None
    if not isinstance(sentences, list):
        raise ValueError(f"Record {row_index} has a malformed sentence_label field.")
    output = []
    for sentence_index, sentence in enumerate(sentences):
        if not isinstance(sentence, dict):
            raise ValueError(
                f"Record {row_index}, sentence {sentence_index} is not an object."
            )
        labels = sentence.get("types", sentence.get("labels", sentence.get("label")))
        output.append(
            labels_from_cell(labels, f"record {row_index}, sentence {sentence_index}")
        )
    return output


def sharegpt_labels(row: dict, row_index: int) -> list[list[str]] | None:
    messages = row.get("messages")
    if messages is None:
        return None
    if not isinstance(messages, list):
        raise ValueError(f"Record {row_index} has a malformed messages field.")
    assistant = [
        message
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]
    if not assistant:
        raise ValueError(f"Record {row_index} has no assistant training target.")
    payload = json.loads(clean_json_text(str(assistant[-1].get("content", ""))))
    if isinstance(payload, dict):
        payload = payload.get("sentence_label", payload.get("labels"))
    if not isinstance(payload, list):
        raise ValueError(f"Record {row_index} assistant target is not a sentence list.")

    output = []
    for sentence_index, sentence in enumerate(payload):
        if isinstance(sentence, dict):
            labels = sentence.get("types", sentence.get("labels", sentence.get("label")))
        else:
            labels = sentence
        output.append(
            labels_from_cell(labels, f"record {row_index}, sentence {sentence_index}")
        )
    return output


def record_labels(row: dict, row_index: int) -> list[list[str]]:
    labels = task_labels(row, row_index)
    if labels is None:
        labels = sharegpt_labels(row, row_index)
    if labels is None:
        raise ValueError(
            f"Record {row_index} has neither sentence_label nor ShareGPT messages."
        )
    return labels


def summarize(rows: Iterable[dict]) -> dict:
    counts: Counter[str] = Counter()
    paragraphs = 0
    sentences = 0
    multilabel_sentences = 0
    image_references = 0
    for row_index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Record {row_index} is not an object.")
        paragraph_labels = record_labels(row, row_index)
        paragraphs += 1
        sentences += len(paragraph_labels)
        multilabel_sentences += sum(len(labels) > 1 for labels in paragraph_labels)
        image_references += len(row.get("images", []))
        for labels in paragraph_labels:
            counts.update(labels)
    return {
        "paragraphs": paragraphs,
        "sentences": sentences,
        "multilabel_sentences": multilabel_sentences,
        "image_references": image_references,
        "labels": {label: counts[label] for label in LABELS},
    }


def markdown_table(stats: dict[str, dict]) -> str:
    header = (
        "| Data | Supported | Entity | Scope | Contradiction | Causal | "
        "Sentences | Paragraphs |"
    )
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, separator]
    for name, values in stats.items():
        labels = values["labels"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{labels['Supported']:,}",
                    f"{labels['Unsupported Entity']:,}",
                    f"{labels['Scope Overgeneralization']:,}",
                    f"{labels['Contradiction']:,}",
                    f"{labels['Unsupported Causal Mechanistic']:,}",
                    f"{values['sentences']:,}",
                    f"{values['paragraphs']:,}",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute aggregate label statistics without exposing records."
    )
    parser.add_argument(
        "--input",
        action="append",
        type=parse_named_path,
        required=True,
        metavar="NAME=PATH",
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = [name for name, _ in args.input]
    if len(names) != len(set(names)):
        raise SystemExit("Input names must be unique.")

    stats = {name: summarize(read_records(path)) for name, path in args.input}
    table = markdown_table(stats)
    print(table, end="")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
