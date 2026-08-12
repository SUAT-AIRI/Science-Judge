from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


LABEL_FILES = {
    "Unsupported Entity": "unsupported_entity.jsonl",
    "Unsupported Causal Mechanistic": "unsupported_causal_mechanistic.jsonl",
    "Scope Overgeneralization": "scope_overgeneralization.jsonl",
    "Contradiction": "contradiction.jsonl",
}

LABEL_SLUGS = {label: Path(filename).stem for label, filename in LABEL_FILES.items()}


def extract(input_path: Path, output_dir: Path) -> Counter:
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_paths = {
        label: output_dir / f".{filename}.tmp"
        for label, filename in LABEL_FILES.items()
    }
    handles = {
        label: path.open("w", encoding="utf-8") for label, path in temp_paths.items()
    }
    counts: Counter = Counter()

    try:
        with input_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}") from exc

                sentences = sample.get("sentence_label")
                if not isinstance(sentences, list):
                    raise ValueError(f"Line {line_number} has no sentence_label list.")

                sample_id = sample.get("sample_id", line_number - 1)
                for sentence_index, sentence in enumerate(sentences):
                    types = sentence.get("types")
                    if not isinstance(types, list):
                        raise ValueError(
                            f"Line {line_number}, sentence {sentence_index} has no types list."
                        )
                    for label in LABEL_FILES:
                        if label not in types:
                            continue

                        record = {
                            "record_id": (
                                f"{sample_id}:{sentence_index}:{LABEL_SLUGS[label]}"
                            ),
                            "sample_id": sample_id,
                            "sentence_index": sentence_index,
                            "claim_text": sample["claim_text"],
                            "evidence_bundle": sample["evidence_bundle"],
                            "target_sentence": sentence,
                        }
                        handles[label].write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                        counts[label] += 1
    finally:
        for handle in handles.values():
            handle.close()

    for label, filename in LABEL_FILES.items():
        temp_paths[label].replace(output_dir / filename)

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the four negative labels from the official Track 1 JSONL."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/negatives"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = extract(args.input, args.output_dir)
    for label in LABEL_FILES:
        print(f"{label}: {counts[label]}")


if __name__ == "__main__":
    main()
