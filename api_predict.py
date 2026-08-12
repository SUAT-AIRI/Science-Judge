from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable

from api_client import ApiClient


LABELS = {
    "Supported",
    "Contradiction",
    "Scope Overgeneralization",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
}

PROMPTS = {
    "boundary": Path(__file__).parent / "prompts" / "boundary_aware.txt",
    "criteria": Path(__file__).parent / "prompts" / "compact_criteria.txt",
}


class PredictionError(ValueError):
    pass


def read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        value = json.loads(text)
        if not isinstance(value, list):
            raise PredictionError(f"Expected a JSON list in {path}.")
        records = value
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not records or not all(isinstance(record, dict) for record in records):
        raise PredictionError(f"No JSON records found in {path}.")
    return records


def sample_id(record: dict, index: int) -> str:
    for key in ("id", "sample_id", "uid"):
        if record.get(key) is not None:
            return str(record[key])
    return f"sample-{index + 1:06d}"


def user_text(record: dict) -> str:
    if isinstance(record.get("user_prompt"), str):
        return record["user_prompt"]
    for message in record.get("messages", []):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    raise PredictionError("Each record needs user_prompt or a text user message.")


def sentence_texts(record: dict) -> list[str]:
    values = record.get("sentences")
    if values is None:
        values = record.get("sentence_label")
    if not isinstance(values, list) or not values:
        raise PredictionError(
            "Each record needs an unlabeled sentences or sentence_label list."
        )
    sentences = []
    for item in values:
        text = item if isinstance(item, str) else item.get("sentence") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise PredictionError("Every sentence entry must contain non-empty text.")
        sentences.append(text)
    return sentences


def request_text(record: dict, sentences: list[str]) -> str:
    items = [{"sentence": sentence} for sentence in sentences]
    return (
        f"{user_text(record)}\n\n"
        "Sentences to label, keep this exact order and do not re-segment:\n"
        f"{json.dumps(items, ensure_ascii=False)}"
    )


def image_paths(record: dict, image_dir: Path | None) -> list[Path]:
    paths = []
    root = image_dir.resolve() if image_dir else None
    for value in record.get("images", []):
        path = Path(str(value))
        if not path.is_absolute():
            if root is None:
                raise PredictionError("Relative image paths require --image-dir.")
            path = root / path
        resolved = path.resolve(strict=True)
        if root is not None and resolved != root and root not in resolved.parents:
            raise PredictionError(f"Image is outside --image-dir: {value}")
        paths.append(resolved)
    return paths


def clean_json(text: str) -> object:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.I)
        value = re.sub(r"\s*```$", "", value)
    match = re.search(r"(\{.*\}|\[.*\])", value, flags=re.S)
    return json.loads(match.group(1) if match else value)


def parse_labels(text: str, expected_count: int) -> list[str]:
    value = clean_json(text)
    if isinstance(value, dict):
        value = value.get("sentence_label") or value.get("labels") or value.get("data")
    if not isinstance(value, list):
        raise PredictionError("API output is not a JSON label list.")
    labels = []
    for item in value:
        raw = item.get("types", item.get("label")) if isinstance(item, dict) else item
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, str) or raw not in LABELS:
            raise PredictionError(f"Invalid predicted label: {raw!r}")
        labels.append(raw)
    if len(labels) != expected_count:
        raise PredictionError(
            f"Label count mismatch: expected {expected_count}, received {len(labels)}."
        )
    return labels


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a released instruction-guided ScienceJudge predictor."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictor", choices=sorted(PROMPTS), required=True)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--allow-data-upload", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.allow_data_upload:
        print(
            "error: pass --allow-data-upload after checking the endpoint's data policy",
            file=sys.stderr,
        )
        return 2
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not args.model:
        print("error: set OPENAI_API_KEY and OPENAI_MODEL", file=sys.stderr)
        return 2

    try:
        records = read_records(args.input)
        prompt = PROMPTS[args.predictor].read_text(encoding="utf-8")
        client = ApiClient(
            api_key=api_key,
            model=args.model,
            base_url=args.base_url,
            api_mode="responses",
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
        predictions = []
        for index, record in enumerate(records):
            sentences = sentence_texts(record)
            response = client.complete(
                prompt,
                request_text(record, sentences),
                image_paths(record, args.image_dir),
                max_tokens=4096,
                temperature=0.0,
            )
            predictions.append(
                {"id": sample_id(record, index), "labels": parse_labels(response, len(sentences))}
            )
        write_jsonl(args.output, predictions)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(predictions)} predictions to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
