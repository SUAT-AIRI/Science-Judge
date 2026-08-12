from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

LABELS = {
    "Supported",
    "Contradiction",
    "Scope Overgeneralization",
    "Unsupported Causal Mechanistic",
    "Unsupported Entity",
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


def resolve_image(value: object, image_dir: Path) -> Any:
    try:
        from PIL import Image
    except ModuleNotFoundError as exc:
        raise PredictionError(
            "VLM dependencies are missing; install requirements-vlm.txt."
        ) from exc

    root = image_dir.resolve()
    path = Path(str(value))
    path = path if path.is_absolute() else root / path
    resolved = path.resolve(strict=True)
    if resolved != root and root not in resolved.parents:
        raise PredictionError(f"Image is outside --image-dir: {value}")
    return Image.open(resolved).convert("RGB")


def input_messages(record: dict, image_dir: Path) -> tuple[list[dict], list[Any]]:
    source = record.get("messages")
    if not isinstance(source, list):
        raise PredictionError("Each record must contain a messages list.")
    image_values = record.get("images", [])
    if not isinstance(image_values, list):
        raise PredictionError("images must be a list.")
    images = [resolve_image(value, image_dir) for value in image_values]

    messages = []
    for message in source:
        if not isinstance(message, dict) or message.get("role") == "assistant":
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "user" and isinstance(content, str) and images:
            parts: list[dict[str, Any]] = [
                {"type": "image", "image": image} for image in images
            ]
            parts.append({"type": "text", "text": content.replace("<image>", "").strip()})
            messages.append({"role": role, "content": parts})
        elif role in {"system", "user"} and isinstance(content, str):
            messages.append({"role": role, "content": content})
    if not any(message["role"] == "user" for message in messages):
        raise PredictionError("Each record must contain a text user message.")
    return messages, images


def parse_labels(text: str) -> list[str]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            raise PredictionError("Model output contains no JSON list.")
        value = json.loads(match.group(0))
    if isinstance(value, dict):
        value = value.get("sentence_label") or value.get("labels")
    if not isinstance(value, list):
        raise PredictionError("Model output is not a label list.")
    labels = []
    for item in value:
        raw = item.get("label", item.get("types")) if isinstance(item, dict) else item
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, str) or raw not in LABELS:
            raise PredictionError(f"Invalid predicted label: {raw!r}")
        labels.append(raw)
    if not labels:
        raise PredictionError("Model returned an empty label list.")
    return labels


def load_model(base_model: Path, adapter: Path):
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ModuleNotFoundError as exc:
        raise PredictionError(
            "VLM dependencies are missing; install requirements-vlm.txt."
        ) from exc

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base_model),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()
    processor = AutoProcessor.from_pretrained(str(base_model), trust_remote_code=True)
    return model, processor, torch


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local ScienceJudge VLM predictor.")
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        records = read_records(args.input)
        model, processor, torch = load_model(args.base_model, args.adapter)
        predictions = []
        for index, record in enumerate(records):
            messages, images = input_messages(record, args.image_dir)
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[prompt], images=images or None, return_tensors="pt"
            ).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            generated = generated[:, inputs["input_ids"].shape[1] :]
            response = processor.decode(generated[0], skip_special_tokens=True)
            predictions.append(
                {"id": sample_id(record, index), "labels": parse_labels(response)}
            )
        write_jsonl(args.output, predictions)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(predictions)} predictions to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
