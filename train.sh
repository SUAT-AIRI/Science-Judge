#!/usr/bin/env bash

set -euo pipefail

VARIANT="${1:-}"
if [[ -z "$VARIANT" ]]; then
  echo "Usage: bash train.sh {base|pattern|operation|scaled_operation|domain}" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$ROOT_DIR/configs/qwen3_vl_qlora.yaml}"
VARIANT_FILE="${VARIANT_FILE:-$ROOT_DIR/configs/training_variants.json}"
DATASET_DIR="${DATASET_DIR:-$ROOT_DIR/data}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/$VARIANT}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-$ROOT_DIR/outputs/$VARIANT.resolved.yaml}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES

if [[ ! -f "$CONFIG_FILE" || ! -f "$VARIANT_FILE" ]]; then
  echo "Missing training configuration." >&2
  exit 2
fi

mapfile -t DATASET_META < <(
  python - "$VARIANT_FILE" "$VARIANT" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
variant = config.get(sys.argv[2])
if not variant:
    raise SystemExit(f"Unknown training variant: {sys.argv[2]}")
print(variant["dataset"])
print(variant["file_name"])
PY
)
if [[ "${#DATASET_META[@]}" -ne 2 ]]; then
  exit 2
fi
DATASET_NAME="${DATASET_META[0]}"
TRAIN_FILE="$DATASET_DIR/${DATASET_META[1]}"
DATASET_INFO="$DATASET_DIR/dataset_info.json"

if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "Missing local training corpus: $TRAIN_FILE" >&2
  exit 2
fi
if [[ ! -f "$DATASET_INFO" ]]; then
  echo "Missing $DATASET_INFO; copy configs/dataset_info.json into DATASET_DIR." >&2
  exit 2
fi
if [[ -d "$OUTPUT_DIR" && -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" && "${OVERWRITE:-0}" != "1" ]]; then
  echo "Output directory is not empty: $OUTPUT_DIR" >&2
  echo "Set OVERWRITE=1 or choose another OUTPUT_DIR." >&2
  exit 2
fi

python - "$TRAIN_FILE" "$DATASET_DIR" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data_root = Path(sys.argv[2])
text = path.read_text(encoding="utf-8")
if path.suffix.lower() == ".jsonl":
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
else:
    rows = json.loads(text)
if not isinstance(rows, list) or not rows:
    raise SystemExit("Training corpus must be a non-empty JSON array or JSONL file.")

token_mismatches = 0
missing_images = 0
missing_assistant = 0
for row in rows:
    messages = row.get("messages", [])
    images = row.get("images", [])
    user_text = "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "user"
    )
    if user_text.count("<image>") != len(images):
        token_mismatches += 1
    if not any(message.get("role") == "assistant" for message in messages):
        missing_assistant += 1
    for image in images:
        image_path = Path(image)
        if not image_path.is_absolute():
            image_path = data_root / image_path
        if not image_path.is_file():
            missing_images += 1

if token_mismatches or missing_images or missing_assistant:
    raise SystemExit(
        "Training-data check failed: "
        f"image_token_mismatches={token_mismatches}, "
        f"missing_images={missing_images}, "
        f"records_without_assistant={missing_assistant}"
    )
print(f"Validated {len(rows)} multimodal training records.")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  IFS=',' read -ra GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
  for GPU_ID in "${GPU_IDS[@]}"; do
    FREE_MEMORY="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID")"
    if [[ "$FREE_MEMORY" -lt 5000 ]]; then
      echo "GPU $GPU_ID has only ${FREE_MEMORY} MiB free." >&2
      exit 2
    fi
  done
fi

mkdir -p "$OUTPUT_DIR" "$(dirname "$RUNTIME_CONFIG")"
python - "$CONFIG_FILE" "$RUNTIME_CONFIG" "$MODEL_PATH" "$DATASET_NAME" "$DATASET_DIR" "$OUTPUT_DIR" <<'PY'
import sys
from pathlib import Path

source, target = map(Path, sys.argv[1:3])
replacements = {
    "model_name_or_path": sys.argv[3],
    "dataset": sys.argv[4],
    "dataset_dir": sys.argv[5],
    "output_dir": sys.argv[6],
}
lines = []
for line in source.read_text(encoding="utf-8").splitlines():
    key = line.split(":", 1)[0].strip() if ":" in line else ""
    if key in replacements and not line.lstrip().startswith("#"):
        lines.append(f"{key}: {replacements[key]}")
    else:
        lines.append(line)
target.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

echo "Variant: $VARIANT"
echo "Dataset: $TRAIN_FILE"
echo "Model: $MODEL_PATH"
echo "Output: $OUTPUT_DIR"

if [[ -n "${LLAMAFACTORY_DIR:-}" ]]; then
  cd "$LLAMAFACTORY_DIR"
fi
llamafactory-cli train "$RUNTIME_CONFIG"
