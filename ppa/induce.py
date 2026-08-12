from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api_client import ApiClient  # noqa: E402


LABEL_FILES = {
    "Unsupported Entity": "unsupported_entity.jsonl",
    "Unsupported Causal Mechanistic": "unsupported_causal_mechanistic.jsonl",
    "Scope Overgeneralization": "scope_overgeneralization.jsonl",
    "Contradiction": "contradiction.jsonl",
}

LABEL_GUIDANCE = {
    "Unsupported Entity": """## 6. 实体替换词典
整理一份“常见被替换实体”清单：哪些实体最常被标注者替换？替换前后的值分别是什么？
例如：Figure 4 → Figure 5, Table 2 → Table 3, Method A → Method B""",
    "Unsupported Causal Mechanistic": """## 6. 因果与机制表达
整理一份标注者常用的因果/机制构造词和句式模板。
例如：“X, which reflects Y”、“This suggests that X”、“X is driven by Y”
标注出哪些词/句式出现频率最高。""",
    "Scope Overgeneralization": """## 6. 范围扩展表达
整理一份标注者常用的泛化操作词和句式模板。
例如：“across all datasets”、“significantly outperforms”、“consistently improves”
分类为：绝对量词类、强化动词类、范围扩展类、确定性升级类。""",
    "Contradiction": """## 6. 矛盾构造手法
整理一份标注者构造矛盾的具体手法。
例如：数值 ±X%、方向取反、张冠李戴（A 的结果套到 B 上）、结论反转、局部截取曲解。
每种手法附 record_id 例证。""",
}

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    system_marker = "=== SYSTEM ===\n"
    user_marker = "\n=== USER ===\n"
    if not text.startswith(system_marker) or user_marker not in text:
        raise ValueError(
            f"Prompt must contain {system_marker.strip()} and {user_marker.strip()}: {path}"
        )
    system, user = text[len(system_marker) :].split(user_marker, maxsplit=1)
    return system.strip(), user.strip()


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} on line {line_number}"
                ) from exc
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as target:
        for record in sorted(records, key=lambda item: item["record_id"]):
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def record_map(records: Iterable[dict], path: Path) -> dict[str, dict]:
    indexed = {}
    for record in records:
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"A record in {path} has no record_id.")
        if record_id in indexed:
            raise ValueError(f"Duplicate record_id in {path}: {record_id}")
        indexed[record_id] = record
    return indexed


def content_hash(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def has_long_verbatim_overlap(
    output: str, source_texts: Iterable[str], window: int = 24
) -> bool:
    def tokens(text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

    output_tokens = tokens(output)
    if len(output_tokens) < window:
        return False
    output_windows = {
        tuple(output_tokens[index : index + window])
        for index in range(len(output_tokens) - window + 1)
    }
    for source in source_texts:
        source_tokens = tokens(source)
        for index in range(len(source_tokens) - window + 1):
            if tuple(source_tokens[index : index + window]) in output_windows:
                return True
    return False


def selected_labels(values: list[str] | None) -> list[str]:
    return values or list(LABEL_FILES)


def build_client(args: argparse.Namespace) -> ApiClient:
    if not args.allow_data_upload:
        raise ValueError(
            "API induction uploads claims, captions, images, or derived reasons. "
            "Pass --allow-data-upload after verifying the configured endpoint "
            "and the dataset's terms."
        )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY in the process environment.")
    if not args.model:
        raise ValueError("Set OPENAI_MODEL or pass --model.")
    return ApiClient(
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )


def reason_request(
    sample: dict,
    label: str,
    image_dir: Path,
    system_template: str,
    user_template: str,
) -> tuple[str, str, list[Path]]:
    target = sample.get("target_sentence")
    if not isinstance(target, dict) or label not in target.get("types", []):
        raise ValueError(f"Sample {sample['sample_id']} has no target for {label}.")

    captions = []
    image_paths = []
    image_root = image_dir.resolve(strict=True)
    for evidence in sample["evidence_bundle"]:
        caption = evidence.get("image_caption") or evidence.get("table_caption") or []
        if isinstance(caption, str):
            caption = [caption]
        captions.append(" ".join(caption))

        relative_path = evidence.get("img_path")
        if relative_path:
            unresolved_path = image_root / Path(relative_path).name
            try:
                image_path = unresolved_path.resolve(strict=True)
            except FileNotFoundError as exc:
                raise FileNotFoundError(
                    f"Image for sample {sample['sample_id']} not found: {unresolved_path}"
                ) from exc
            if image_root not in image_path.parents or not image_path.is_file():
                raise ValueError(
                    f"Image for sample {sample['sample_id']} is outside --image-dir."
                )
            if image_path not in image_paths:
                image_paths.append(image_path)

    values = {
        "captions_text": "\n".join(filter(None, captions)),
        "claim_text": sample["claim_text"],
        "sentence_text": target["sentence"],
        "all_labels": ", ".join(target["types"]),
    }
    return (
        system_template.format_map(values),
        user_template.format_map(values),
        image_paths,
    )


def run_reasons(args: argparse.Namespace) -> int:
    client = build_client(args)
    system_template, user_template = load_prompt(args.prompt)
    prompt_hash = content_hash({"system": system_template, "user": user_template})
    states = {}
    cached_reasons = {}

    for label in selected_labels(args.label):
        filename = LABEL_FILES[label]
        input_path = args.input_dir / filename
        output_path = args.output_dir / filename
        samples = read_jsonl(input_path)
        sample_index = record_map(samples, input_path)

        existing = (
            {}
            if args.overwrite or not output_path.exists()
            else record_map(read_jsonl(output_path), output_path)
        )
        for record_id, record in existing.items():
            source = sample_index.get(record_id)
            if source is None:
                raise ValueError(
                    f"Existing output does not match the current input: {record_id}"
                )
            if (
                record.get("label") != label
                or record.get("model") != args.model
                or record.get("prompt_sha256") != prompt_hash
                or record.get("source_sha256") != content_hash(source)
            ):
                raise ValueError(
                    f"Existing output has incompatible provenance: {record_id}. "
                    "Use --overwrite to start a new run."
                )
            validate_reason(record["reason"], source)
            key = sentence_key(source)
            signature = sentence_source_hash(source)
            cached = cached_reasons.get(key)
            if cached and (
                cached["signature"] != signature or cached["reason"] != record["reason"]
            ):
                raise ValueError(
                    f"Conflicting completed reasons for the same sentence: {key}"
                )
            cached_reasons[key] = {
                "signature": signature,
                "reason": record["reason"],
            }

        states[label] = {
            "output_path": output_path,
            "samples": samples,
            "existing": existing,
        }
        print(
            f"{label}: {len(existing)} complete, "
            f"{len(samples) - len(existing)} pending",
            flush=True,
        )

    groups = {}
    for label, state in states.items():
        for sample in state["samples"]:
            if sample["record_id"] in state["existing"]:
                continue
            key = sentence_key(sample)
            signature = sentence_source_hash(sample)
            group = groups.setdefault(key, {"signature": signature, "members": []})
            if group["signature"] != signature:
                raise ValueError(f"Conflicting source records for sentence: {key}")
            group["members"].append((label, sample))

    for key in list(groups):
        cached = cached_reasons.get(key)
        if not cached:
            continue
        if cached["signature"] != groups[key]["signature"]:
            raise ValueError(f"Cached reason does not match source sentence: {key}")
        save_reason_group(
            groups.pop(key),
            cached["reason"],
            states,
            args.model,
            prompt_hash,
        )

    pending_groups = list(groups.items())
    pending_total = len(pending_groups)
    if args.limit is not None:
        pending_groups = pending_groups[: args.limit]
    print(
        "Unique sentence-level API calls selected: "
        f"{len(pending_groups)}/{pending_total}"
    )

    def analyze(item: tuple[str, dict]) -> tuple[dict, str]:
        _, group = item
        label, sample = group["members"][0]
        system_prompt, user_prompt, image_paths = reason_request(
            sample,
            label,
            args.image_dir,
            system_template,
            user_template,
        )
        reason = client.complete(
            system_prompt,
            user_prompt,
            image_paths,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        validate_reason(reason, sample)
        return group, reason

    total_failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(analyze, item): item[0] for item in pending_groups}
        for completed, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            try:
                group, reason = future.result()
                save_reason_group(group, reason, states, args.model, prompt_hash)
                print(
                    f"  {completed}/{len(pending_groups)} sentence_id={key}",
                    flush=True,
                )
            except Exception as exc:
                total_failures += 1
                print(
                    f"  failed sentence_id={key}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    return 1 if total_failures else 0


def sentence_key(sample: dict) -> str:
    return f"{sample['sample_id']}:{sample['sentence_index']}"


def sentence_source_hash(sample: dict) -> str:
    return content_hash(
        {
            "sample_id": sample["sample_id"],
            "sentence_index": sample["sentence_index"],
            "claim_text": sample["claim_text"],
            "evidence_bundle": sample["evidence_bundle"],
            "target_sentence": sample["target_sentence"],
        }
    )


def validate_reason(reason: str, sample: dict) -> None:
    expected_labels = [item for item in target_labels(sample) if item in LABEL_FILES]
    present_labels = [
        item
        for item in LABEL_FILES
        if re.search(rf"(?m)^\s*{re.escape(item)}\s*[：:]", reason)
    ]
    missing = [item for item in expected_labels if item not in present_labels]
    unexpected = [item for item in present_labels if item not in expected_labels]
    if missing:
        raise ValueError(
            "API output is missing required label sections: " + ", ".join(missing)
        )
    if unexpected:
        raise ValueError(
            "API output contains unexpected label sections: " + ", ".join(unexpected)
        )

    source_texts = [sample["claim_text"], target_text(sample)]
    for evidence in sample["evidence_bundle"]:
        caption = evidence.get("image_caption") or evidence.get("table_caption") or []
        source_texts.extend([caption] if isinstance(caption, str) else caption)
    if has_long_verbatim_overlap(reason, source_texts):
        raise ValueError("API output reproduces a long span from the source sample.")


def save_reason_group(
    group: dict,
    reason: str,
    states: dict,
    model: str,
    prompt_hash: str,
) -> None:
    for label, sample in group["members"]:
        record = {
            "record_id": sample["record_id"],
            "sample_id": sample["sample_id"],
            "sentence_index": sample["sentence_index"],
            "label": label,
            "reason": reason,
            "model": model,
            "prompt_sha256": prompt_hash,
            "source_sha256": content_hash(sample),
        }
        state = states[label]
        state["existing"][record["record_id"]] = record
        write_jsonl(state["output_path"], state["existing"].values())


def target_labels(sample: dict) -> list[str]:
    target = sample.get("target_sentence")
    if not isinstance(target, dict) or not isinstance(target.get("types"), list):
        raise ValueError(f"Record {sample.get('record_id')} has no target labels.")
    return target["types"]


def target_text(sample: dict) -> str:
    target = sample.get("target_sentence")
    if not isinstance(target, dict) or not isinstance(target.get("sentence"), str):
        raise ValueError(f"Record {sample.get('record_id')} has no target sentence.")
    return target["sentence"]


def extract_label_reason(text: str, target_label: str) -> str:
    labels = "|".join(
        re.escape(label) for label in sorted(LABEL_FILES, key=len, reverse=True)
    )
    pattern = (
        rf"(?ms)^\s*{re.escape(target_label)}\s*[：:]\s*(.*?)"
        rf"(?=^\s*(?:{labels})\s*[：:]|\Z)"
    )
    match = re.search(pattern, text)
    if match:
        return match.group(1).strip()
    return ""


def run_patterns(args: argparse.Namespace) -> int:
    client = build_client(args)
    system_template, user_template = load_prompt(args.prompt)
    prompt_hash = content_hash({"system": system_template, "user": user_template})
    failures = 0

    for label in selected_labels(args.label):
        input_path = args.input_dir / LABEL_FILES[label]
        output_path = args.output_dir / Path(LABEL_FILES[label]).with_suffix(".md")
        records = read_jsonl(input_path)
        record_map(records, input_path)
        reason_models = {record.get("model") for record in records}
        reason_prompt_hashes = {record.get("prompt_sha256") for record in records}
        if reason_models != {args.model}:
            raise ValueError(
                f"Reason records were not produced by the selected model: {input_path}"
            )
        if len(reason_prompt_hashes) != 1 or None in reason_prompt_hashes:
            raise ValueError(
                f"Reason records contain mixed or missing prompt provenance: {input_path}"
            )
        reason_hash = content_hash(
            sorted(records, key=lambda record: record["record_id"])
        )
        provenance = {
            "label": label,
            "model": args.model,
            "prompt_sha256": prompt_hash,
            "reason_prompt_sha256": next(iter(reason_prompt_hashes)),
            "reasons_sha256": reason_hash,
        }
        if output_path.exists() and not args.overwrite:
            existing_provenance = read_report_provenance(output_path)
            if existing_provenance != provenance:
                raise ValueError(
                    f"Existing report has incompatible provenance: {output_path}. "
                    "Use --overwrite to regenerate it."
                )
            print(f"{label}: already complete with matching provenance")
            continue

        filtered = []
        for record in records:
            if record.get("label") != label:
                raise ValueError(
                    f"Reason record has the wrong label: {record.get('record_id')}"
                )
            reason = extract_label_reason(record["reason"], label)
            if reason:
                filtered.append((record["record_id"], reason))
        if not filtered:
            print(f"{label}: no usable reasons", file=sys.stderr)
            failures += 1
            continue

        reasons_text = "\n\n".join(
            f"#{record_id}\n{reason}" for record_id, reason in filtered
        )
        values = {
            "target_label": label,
            "reason_count": len(filtered),
            "reasons_text": reasons_text,
            "label_guidance": LABEL_GUIDANCE[label],
        }

        try:
            report = client.complete(
                system_template.format_map(values),
                user_template.format_map(values),
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
            )
            if has_long_verbatim_overlap(report, (reason for _, reason in filtered)):
                raise ValueError(
                    "Pattern report reproduces a long span from a sample reason."
                )
            missing_sections = [
                section
                for section in range(1, 7)
                if not re.search(rf"(?m)^##\s+{section}\.", report)
            ]
            if missing_sections:
                raise ValueError(
                    "Pattern report is missing required sections: "
                    + ", ".join(map(str, missing_sections))
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            header = (
                "<!-- sciencejudge-provenance: "
                + json.dumps(provenance, ensure_ascii=True, sort_keys=True)
                + " -->\n"
            )
            output_path.write_text(header + report + "\n", encoding="utf-8")
            print(f"{label}: summarized {len(filtered)} reasons")
        except Exception as exc:
            failures += 1
            print(f"{label}: {exc}", file=sys.stderr)

    return 1 if failures else 0


def read_report_provenance(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Report is empty: {path}")
    first_line = lines[0]
    prefix = "<!-- sciencejudge-provenance: "
    suffix = " -->"
    if not first_line.startswith(prefix) or not first_line.endswith(suffix):
        raise ValueError(f"Report has no valid provenance header: {path}")
    try:
        return json.loads(first_line[len(prefix) : -len(suffix)])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Report has invalid provenance JSON: {path}") from exc


def add_api_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--allow-data-upload",
        action="store_true",
        help="Confirm that task data may be sent to the configured API endpoint.",
    )
    parser.add_argument(
        "--label", action="append", choices=list(LABEL_FILES), metavar="LABEL"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Induce reusable negative patterns from labeled examples."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    reasons = commands.add_parser(
        "reasons", help="Generate one analysis per unique negative sentence."
    )
    add_api_args(reasons)
    reasons.add_argument("--input-dir", type=Path, default=Path("outputs/negatives"))
    reasons.add_argument("--output-dir", type=Path, default=Path("outputs/reasons"))
    reasons.add_argument("--image-dir", type=Path, required=True)
    reasons.add_argument("--prompt", type=Path, default=PROMPT_DIR / "reason.txt")
    reasons.add_argument("--workers", type=int, default=5)
    reasons.add_argument("--max-tokens", type=int, default=2048)
    reasons.add_argument(
        "--limit", type=int, help="Maximum number of unique API calls for this run."
    )
    reasons.add_argument("--overwrite", action="store_true")

    patterns = commands.add_parser(
        "patterns", help="Summarize sample reasons into label-specific patterns."
    )
    add_api_args(patterns)
    patterns.set_defaults(timeout=600)
    patterns.add_argument("--input-dir", type=Path, default=Path("outputs/reasons"))
    patterns.add_argument("--output-dir", type=Path, default=Path("outputs/patterns"))
    patterns.add_argument("--prompt", type=Path, default=PROMPT_DIR / "pattern.txt")
    patterns.add_argument("--max-tokens", type=int, default=8192)
    patterns.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        status = run_reasons(args) if args.command == "reasons" else run_patterns(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        status = 2
    raise SystemExit(status)


if __name__ == "__main__":
    main()
