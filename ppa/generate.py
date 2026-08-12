from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api_client import ApiClient  # noqa: E402


PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
LABELS = {
    "Contradiction",
    "Unsupported Entity",
    "Unsupported Causal Mechanistic",
    "Scope Overgeneralization",
}
OPERATION_STRATEGIES = {"operation", "scaled_operation", "domain"}

REF_RE = re.compile(
    r"\b(?:extended\s+data\s+)?(?:fig(?:ure)?|table)s?\.?\s*"
    r"(?:[A-Za-z]?\d+(?:\.\d+)?(?:\s*\([A-Za-z0-9]+\)|[A-Za-z])?"
    r"(?:-(?:middle|upper|lower|top|bottom))?(?:\s+(?:left|right|center))?)",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"\b[\w%+.-]+\b", re.UNICODE)
NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?$")
MECHANISM_RE = re.compile(
    r"\b(suggesting|indicating|revealing|implying|because|drives?|causes?|"
    r"mediates?|governs?|mechanis(?:m|tic)|through|by|due to|thereby)\b",
    re.IGNORECASE,
)
SCOPE_RE = re.compile(
    r"\b(all|every|entire|throughout|across all|in all|any|regardless of|"
    r"always|uniformly|consistently)\b",
    re.IGNORECASE,
)
POLARITY_PAIRS = (
    ("higher", "lower"),
    ("better", "worse"),
    ("larger", "smaller"),
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("increasing", "decreasing"),
    ("faster", "slower"),
    ("more", "less"),
    ("maximum", "minimum"),
    ("positive", "negative"),
    ("before", "after"),
    ("helpful", "harmful"),
    ("improve", "worsen"),
    ("improves", "worsens"),
    ("improved", "worsened"),
    ("outperforms", "underperforms"),
    ("superior", "inferior"),
    ("stable", "unstable"),
    ("succeeds", "fails"),
    ("success", "failure"),
    ("effective", "ineffective"),
    ("present", "absent"),
    ("allows", "prevents"),
    ("same", "different"),
    ("with", "without"),
)


class GenerationError(ValueError):
    pass


def read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        value = json.loads(text)
        if not isinstance(value, list):
            raise GenerationError(f"Expected a JSON list in {path}.")
        records = value
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not records or not all(isinstance(record, dict) for record in records):
        raise GenerationError(f"No JSON records found in {path}.")
    return records


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def content_hash(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_id(record: dict, index: int) -> str:
    for key in ("id", "sample_id", "uid"):
        if record.get(key) is not None:
            return str(record[key])
    return str(index)


def source_index(records: list[dict]) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for index, record in enumerate(records):
        key = source_id(record, index)
        if key in indexed:
            raise GenerationError(f"Duplicate source id: {key!r}.")
        indexed[key] = record
    return indexed


def sentence_types(sentence: dict) -> list[str]:
    value = sentence.get("types", sentence.get("label", []))
    if isinstance(value, str):
        return [value]
    return list(value) if isinstance(value, list) else []


def selected_sentence(source: dict, sentence_index: int) -> str:
    sentences = source.get("sentence_label")
    if not isinstance(sentences, list) or not 0 <= sentence_index < len(sentences):
        raise GenerationError(f"Invalid sentence_index: {sentence_index}.")
    item = sentences[sentence_index]
    if not isinstance(item, dict) or sentence_types(item) != ["Supported"]:
        raise GenerationError("The selected source sentence must be Supported only.")
    sentence = item.get("sentence")
    if not isinstance(sentence, str) or not sentence.strip():
        raise GenerationError("The selected source sentence is empty.")
    claim = source.get("claim_text")
    if not isinstance(claim, str) or claim.count(sentence) != 1:
        raise GenerationError("The selected sentence is not unique in claim_text.")
    return sentence


def captions_text(source: dict) -> str:
    parts: list[str] = []
    for index, evidence in enumerate(source.get("evidence_bundle", []), start=1):
        if not isinstance(evidence, dict):
            continue
        captions: list[str] = []
        for key, value in evidence.items():
            if "caption" not in key.lower():
                continue
            if isinstance(value, list):
                captions.extend(str(item) for item in value if item)
            elif value:
                captions.append(str(value))
        if captions:
            parts.append(f"Evidence {index}: " + " ".join(captions))
    return "\n".join(parts) or "No textual caption supplied."


def image_paths(source: dict, image_dir: Path | None) -> list[Path]:
    if image_dir is None:
        return []
    root = image_dir.resolve()
    values = source.get("images", [])
    if not values:
        values = [
            evidence.get("img_path")
            for evidence in source.get("evidence_bundle", [])
            if isinstance(evidence, dict) and evidence.get("img_path")
        ]
    if not isinstance(values, list):
        raise GenerationError("images must be a list.")
    resolved_paths = []
    for value in values:
        path = Path(str(value))
        path = path if path.is_absolute() else root / path
        resolved = path.resolve(strict=True)
        if resolved != root and root not in resolved.parents:
            raise GenerationError(f"Image is outside --image-dir: {value}")
        resolved_paths.append(resolved)
    return resolved_paths


def marker_section(text: str, name: str) -> str:
    pattern = rf"(?ms)^\[{re.escape(name)}\]\s*(.*?)(?=^\[[A-Z_]+\]\s*|\Z)"
    match = re.search(pattern, text)
    if not match:
        raise GenerationError(f"Prompt snapshot is missing [{name}].")
    return match.group(1).strip()


def markdown_sections(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[match.group(1).strip()] = text[start:end].strip()
    return sections


def field(block: str, name: str) -> str:
    match = re.search(rf"(?m)^{re.escape(name)}:\s*(.+)$", block)
    if not match:
        raise GenerationError(f"Operation prompt is missing {name!r}.")
    return match.group(1).strip()


def flatten_patterns(inventory: dict) -> dict[str, dict]:
    patterns: dict[str, dict] = {}
    for label, entries in inventory.get("patterns", {}).items():
        if label not in LABELS or not isinstance(entries, list):
            raise GenerationError("Invalid pattern inventory.")
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise GenerationError("Invalid pattern specification.")
            if entry["name"] in patterns:
                raise GenerationError(f"Duplicate pattern: {entry['name']}.")
            patterns[entry["name"]] = {**entry, "label": label}
    return patterns


def prepare_job(
    plan: dict,
    plan_index: int,
    strategy: str,
    sources: dict[str, dict],
    inventory: dict,
) -> dict:
    job_id = str(plan.get("job_id", plan_index))
    key = str(plan.get("source_id", ""))
    if key not in sources:
        raise GenerationError(f"Job {job_id}: unknown source_id {key!r}.")
    sentence_index = plan.get("sentence_index")
    if isinstance(sentence_index, bool) or not isinstance(sentence_index, int):
        raise GenerationError(f"Job {job_id}: sentence_index must be an integer.")
    source = sources[key]
    old_sentence = selected_sentence(source, sentence_index)

    if strategy == "pattern":
        pattern_name = plan.get("pattern")
        patterns = flatten_patterns(inventory)
        if pattern_name not in patterns:
            raise GenerationError(f"Job {job_id}: unknown pattern {pattern_name!r}.")
        specification = patterns[pattern_name]
        operation = specification["operator"]
        target_label = specification["label"]
    else:
        pattern_name = None
        operation = plan.get("operation")
        specification = inventory.get("operators", {}).get(operation)
        if not isinstance(specification, dict):
            raise GenerationError(f"Job {job_id}: unknown operation {operation!r}.")
        target_label = specification.get("label")

    if target_label not in LABELS:
        raise GenerationError(f"Job {job_id}: invalid target label.")
    return {
        "job_id": job_id,
        "source_id": key,
        "sentence_index": sentence_index,
        "strategy": strategy,
        "pattern": pattern_name,
        "operation": operation,
        "target_label": target_label,
        "old_sentence": old_sentence,
        "source": source,
        "specification": specification,
    }


def render_pattern_prompt(job: dict, snapshot: str) -> tuple[str, str]:
    system = marker_section(snapshot, "API_SYSTEM_PROMPT")
    template = marker_section(snapshot, "API_USER_TEMPLATE")
    guidance = markdown_sections(marker_section(snapshot, "LABEL_GUIDANCE"))
    label_guidance = guidance.get(job["target_label"])
    if not label_guidance:
        raise GenerationError(f"No guidance for {job['target_label']}.")
    specification = job["specification"]
    selected = (
        f"Selected fine-grained pattern: {specification['name']}\n"
        f"Pattern operation: {specification['description']}\n"
        f"Applicability: {specification['applicability']}\n\n"
    )
    values = {
        "captions_text": captions_text(job["source"]),
        "claim_text": job["source"]["claim_text"],
        "target_label": job["target_label"],
        "candidate_sentences": json.dumps(
            [job["old_sentence"]], ensure_ascii=False
        ),
        "label_guidance": selected + label_guidance,
    }
    return system, template.format_map(values)


def render_operation_prompt(job: dict, snapshot: str) -> tuple[str, str]:
    system = marker_section(snapshot, "API_SYSTEM_PROMPT")
    template = marker_section(snapshot, "API_USER_TEMPLATE")
    operation_blocks = markdown_sections(marker_section(snapshot, "NEGATIVE_OPS"))
    few_shots = markdown_sections(marker_section(snapshot, "FEW_SHOTS"))
    block = operation_blocks.get(job["operation"])
    examples = few_shots.get(job["operation"])
    if not block or not examples:
        raise GenerationError(f"No prompt material for {job['operation']}.")
    prompt_label = field(block, "label")
    if prompt_label != job["target_label"]:
        raise GenerationError(f"Prompt/inventory label mismatch for {job['operation']}.")
    values = {
        "captions": captions_text(job["source"]),
        "claim": job["source"]["claim_text"],
        "old_sentence": job["old_sentence"],
        "operation": job["operation"],
        "operation_title": field(block, "title"),
        "target_label": job["target_label"],
        "operation_description": field(block, "description"),
        "few_shots": examples,
    }
    return system, template.format_map(values)


def clean_json(text: str) -> dict:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(value[start : end + 1])
    if not isinstance(payload, dict):
        raise GenerationError("Generation response is not a JSON object.")
    return payload


def normalized(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def edit_ratio(old: str, new: str) -> float:
    return 1.0 - difflib.SequenceMatcher(None, old, new).ratio()


def changed_blocks(old: str, new: str) -> list[tuple[str, str, str]]:
    old_tokens, new_tokens = old.split(), new.split()
    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens)
    return [
        (tag, " ".join(old_tokens[i1:i2]), " ".join(new_tokens[j1:j2]))
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]


def references(text: str) -> list[str]:
    return [normalized(value) for value in REF_RE.findall(text)]


def reference_skeleton(text: str) -> str:
    return normalized(REF_RE.sub(" REFERENCE ", text))


def appended_text(old: str, new: str) -> str:
    old_stem = old.rstrip(" \t\r\n.,;:")
    if old_stem and new.startswith(old_stem):
        return new[len(old_stem) :].strip(" \t\r\n.,;:")
    blocks = changed_blocks(old, new)
    if len(blocks) == 1 and blocks[0][0] == "insert":
        return blocks[0][2]
    return ""


def token_overlap(left: str, right: str) -> float:
    left_tokens = {token for token in WORD_RE.findall(left.lower()) if len(token) > 3}
    right_tokens = {token for token in WORD_RE.findall(right.lower()) if len(token) > 3}
    return len(left_tokens & right_tokens) / len(left_tokens) if left_tokens else 0.0


def contains_direction_flip(old: str, new: str) -> bool:
    old_lower, new_lower = old.lower(), new.lower()
    for left, right in POLARITY_PAIRS:
        left_old = re.search(rf"\b{re.escape(left)}\b", old_lower)
        right_old = re.search(rf"\b{re.escape(right)}\b", old_lower)
        left_new = re.search(rf"\b{re.escape(left)}\b", new_lower)
        right_new = re.search(rf"\b{re.escape(right)}\b", new_lower)
        if (left_old and not left_new and right_new) or (
            right_old and not right_new and left_new
        ):
            return True
    for phrase in ("do not", "does not", "without"):
        if (phrase in old_lower) != (phrase in new_lower):
            return True
    return False


def operation_gate(job: dict, new: str) -> tuple[str, list[str]]:
    old = job["old_sentence"]
    operation = job["operation"]
    source = job["source"]
    captions = captions_text(source)
    ratio = edit_ratio(old, new)
    blocks = changed_blocks(old, new)

    if operation == "citation_entity_swap":
        old_refs, new_refs = references(old), references(new)
        if not old_refs or not new_refs:
            return "drop", ["missing_reference"]
        if reference_skeleton(old) != reference_skeleton(new):
            return "review", ["changed_more_than_reference"]
        if any(reference in normalized(captions) for reference in new_refs):
            return "review", ["new_reference_may_be_supported"]
        return "keep", ["single_reference_swap"]

    if operation == "neighbor_context_misbind":
        if ratio > 0.16 or len(blocks) != 1:
            return "drop", ["not_single_local_slot"]
        _, old_part, new_part = blocks[0]
        old_words, new_words = WORD_RE.findall(old_part), WORD_RE.findall(new_part)
        if not old_words or not new_words:
            return "drop", ["empty_replacement_side"]
        if all(NUMBER_RE.match(token) for token in old_words + new_words):
            return "review", ["numeric_condition_not_entity"]
        if references(old_part) or references(new_part):
            return "review", ["citation_change_not_neighbor_entity"]
        if normalized(old_part) in normalized(new_part) or normalized(new_part) in normalized(old_part):
            return "review", ["possible_paraphrase_or_specificity_change"]
        context = normalized(source.get("claim_text", "") + " " + captions)
        if normalized(new_part) not in context:
            return "review", ["replacement_not_grounded_in_neighbor_context"]
        return "keep", ["single_neighbor_entity_slot"]

    if operation == "scope_broadening":
        if re.search(r"\bfor each\b", old, re.I) and re.search(r"\bfor all\b", new, re.I):
            return "drop", ["each_to_all_near_equivalent"]
        if not SCOPE_RE.search(new):
            if references(old) and references(new) and reference_skeleton(old) == reference_skeleton(new):
                return "keep", ["panel_or_subtable_to_whole_reference"]
            return "review", ["no_explicit_scope_broadener"]
        if ratio > 0.22 or len(blocks) > 2:
            return "review", ["scope_edit_not_local"]
        return "keep", ["explicit_local_scope_expansion"]

    if operation == "comparison_direction_reversal":
        if ratio > 0.18 or len(blocks) > 2:
            return "review", ["direction_edit_not_local"]
        if not contains_direction_flip(old, new):
            if job.get("pattern") == "numeric_parameter_value_change":
                old_numbers = [token for token in WORD_RE.findall(old) if NUMBER_RE.match(token)]
                new_numbers = [token for token in WORD_RE.findall(new) if NUMBER_RE.match(token)]
                if old_numbers != new_numbers:
                    return "keep", ["single_numeric_value_change"]
            return "review", ["direction_pair_not_verified"]
        return "keep", ["single_direction_reversal"]

    if operation == "appended_mechanism_clause":
        addition = appended_text(old, new)
        if not addition:
            if job["strategy"] == "pattern" and MECHANISM_RE.search(new) and not MECHANISM_RE.search(old):
                if ratio <= 0.42 and len(blocks) <= 2:
                    return "keep", ["local_mechanistic_upgrade"]
            return "drop", ["not_a_single_mechanistic_edit"]
        if ratio > 0.42:
            return "review", ["mechanism_addition_too_large"]
        if not MECHANISM_RE.search(addition):
            return "review", ["no_mechanistic_link"]
        if token_overlap(addition, captions) >= 0.62:
            return "review", ["mechanism_may_be_supported_by_caption"]
        return "keep", ["unsupported_appended_mechanism"]

    return "drop", ["unknown_operation"]


def validate_payload(job: dict, payload: dict) -> tuple[str, list[str]]:
    if not payload.get("changed"):
        return "drop", [str(payload.get("reason", "changed_false"))]
    if payload.get("target_label") != job["target_label"]:
        return "drop", ["target_label_mismatch"]
    if job["strategy"] in OPERATION_STRATEGIES and payload.get("operation") != job["operation"]:
        return "drop", ["operation_mismatch"]
    if payload.get("old_sentence") != job["old_sentence"]:
        return "drop", ["old_sentence_mismatch"]
    new = payload.get("new_sentence")
    if not isinstance(new, str) or not new.strip() or new == job["old_sentence"]:
        return "drop", ["empty_or_unchanged"]
    if job["source"]["claim_text"].count(job["old_sentence"]) != 1:
        return "drop", ["old_sentence_not_unique"]
    return operation_gate(job, new.strip())


def apply_payload(job: dict, payload: dict) -> dict:
    sample = copy.deepcopy(job["source"])
    old, new = job["old_sentence"], payload["new_sentence"].strip()
    sample["claim_text"] = sample["claim_text"].replace(old, new, 1)
    sentence = sample["sentence_label"][job["sentence_index"]]
    sentence["sentence"] = new
    sentence["types"] = [job["target_label"]]
    sample["ppa_augmentation"] = {
        "strategy": job["strategy"],
        "pattern": job["pattern"],
        "operation": job["operation"],
        "target_label": job["target_label"],
        "source_id": job["source_id"],
        "sentence_index": job["sentence_index"],
        "old_sentence": old,
        "new_sentence": new,
    }
    return sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and conservatively screen local PPA candidates."
    )
    parser.add_argument(
        "--strategy",
        choices=("pattern", "operation", "scaled_operation", "domain"),
        required=True,
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=Path(__file__).with_name("inventory.json"))
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    parser.add_argument("--api-mode", choices=("chat", "responses"), default="chat")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--limit", type=int)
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
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2

    try:
        sources = source_index(read_records(args.input))
        plans = read_records(args.plan)
        inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        jobs = [
            prepare_job(plan, index, args.strategy, sources, inventory)
            for index, plan in enumerate(plans)
        ]
        if len({job["job_id"] for job in jobs}) != len(jobs):
            raise GenerationError("Duplicate job_id in augmentation plan.")
        plan_keys = [
            (
                job["source_id"],
                job["sentence_index"],
                job["pattern"] or job["operation"],
            )
            for job in jobs
        ]
        if len(set(plan_keys)) != len(plan_keys):
            raise GenerationError("Duplicate source/sentence/transformation plan.")
        if args.limit is not None:
            jobs = jobs[: args.limit]

        prompt_path = PROMPT_DIR / (
            "pattern_generation.txt"
            if args.strategy == "pattern"
            else "operation_generation.txt"
        )
        snapshot = prompt_path.read_text(encoding="utf-8")
        provenance = {
            "strategy": args.strategy,
            "model": args.model,
            "prompt_sha256": hashlib.sha256(snapshot.encode("utf-8")).hexdigest(),
            "inventory_sha256": content_hash(inventory),
        }
        client = ApiClient(
            api_key=api_key,
            model=args.model,
            base_url=args.base_url,
            api_mode=args.api_mode,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
        results = []
        accepted = []
        accepted_texts: set[tuple[str, str]] = set()
        for number, job in enumerate(jobs, start=1):
            try:
                if args.strategy == "pattern":
                    system, user = render_pattern_prompt(job, snapshot)
                else:
                    system, user = render_operation_prompt(job, snapshot)
                response = client.complete(
                    system,
                    user,
                    image_paths(job["source"], args.image_dir),
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                payload = clean_json(response)
                status, reasons = validate_payload(job, payload)
                if status == "keep":
                    candidate_key = (
                        job["target_label"],
                        normalized(payload["new_sentence"]),
                    )
                    if candidate_key in accepted_texts:
                        status, reasons = "drop", ["duplicate_generated_sentence"]
                    else:
                        accepted_texts.add(candidate_key)
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                payload = None
                status, reasons = "error", [str(exc)]
            result = {
                "job_id": job["job_id"],
                "source_id": job["source_id"],
                "sentence_index": job["sentence_index"],
                "strategy": job["strategy"],
                "pattern": job["pattern"],
                "operation": job["operation"],
                "target_label": job["target_label"],
                "status": status,
                "reasons": reasons,
                "payload": payload,
                **provenance,
            }
            results.append(result)
            if status == "keep" and payload is not None:
                accepted.append(apply_payload(job, payload))
            print(f"{number}/{len(jobs)} {job['job_id']}: {status}", flush=True)

        status_counts = Counter(result["status"] for result in results)
        reason_counts = Counter(
            reason for result in results for reason in result["reasons"]
        )
        label_status = {
            label: dict(
                Counter(
                    result["status"]
                    for result in results
                    if result["target_label"] == label
                )
            )
            for label in sorted(LABELS)
        }
        transformation_status = {}
        for result in results:
            name = result["pattern"] or result["operation"]
            transformation_status.setdefault(name, Counter())[result["status"]] += 1
        report = {
            **provenance,
            "jobs": len(jobs),
            "accepted": len(accepted),
            "acceptance_rate": len(accepted) / len(jobs) if jobs else 0.0,
            "status_counts": dict(status_counts),
            "reason_counts": dict(reason_counts),
            "status_by_label": label_status,
            "status_by_transformation": {
                name: dict(counts)
                for name, counts in sorted(transformation_status.items())
            },
        }
        write_jsonl(args.output_dir / "results.jsonl", results)
        write_jsonl(args.output_dir / "accepted.jsonl", accepted)
        write_json(args.output_dir / "report.json", report)
        print(json.dumps(report, ensure_ascii=False))
        return 1 if status_counts.get("error") else 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
