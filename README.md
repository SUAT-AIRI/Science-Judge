# [NLPCC 2026] ScienceJudge: Pattern Perturbation Augmentation for Sentence-Level Scientific Claim Verification

Official code repository for **ScienceJudge**, our NLPCC 2026 Shared Task 10
Track 1 system.

ScienceJudge models fine-grained reporting errors as recurring transformations
of evidence--claim relations. Pattern Perturbation Augmentation (PPA) turns
these transformations into controlled hard negatives, and Class-Weighted
Ensemble Inference combines complementary local vision-language and
instruction-guided LLM predictors.

## News

- **NLPCC 2026:** ScienceJudge ranked 1st on the official Track 1 leaderboard.

## Method

PPA uses three complementary augmentation strategies:

- **Pattern-Level Instantiation** preserves a fine-grained error pattern,
  including its target slot, relation change, and applicability conditions.
- **Operation-Level Abstraction** groups related patterns into reusable
  relation-changing operations. Scaled Operation PPA increases the number of
  accepted realizations under the same operation inventory.
- **Cross-Domain Transfer** applies the operations to Supported evidence from
  additional scientific domains.

The final system ensembles seven hard-label predictors: five local
vision-language predictors trained with Base Training, Pattern PPA, Operation
PPA, Scaled Operation PPA, and Domain PPA, plus Boundary-aware and
Compact-criteria instruction-guided LLM predictors. Every predictor has one
raw vote; the released class multipliers reweight aggregate votes by predicted
label.

## Results

On the fixed local development set, ScienceJudge achieves an official average
score of **0.8692**, compared with **0.8124** for Base Training. The submitted
system ranked 1st on the official Track 1 final leaderboard with **0.6890**.

## Repository Layout

```text
sciencejudge/
|-- api_client.py                 # Minimal multimodal API client
|-- api_predict.py                # Two instruction-guided LLM predictors
|-- data_stats.py                 # Aggregate private-corpus statistics
|-- ensemble.py                   # Equal model votes and class multipliers
|-- statistics.py                 # Paired paragraph-level stability analysis
|-- train.sh                      # Checked LLaMA-Factory training entry point
|-- vlm_predict.py                # Qwen3-VL adapter inference
|-- configs/
|   |-- dataset_info.json         # LLaMA-Factory dataset registration
|   |-- ensemble.json             # Seven predictors and recorded weights
|   |-- qwen3_vl_qlora.yaml       # Shared 4-bit QLoRA configuration
|   `-- training_variants.json    # Local predictor dataset mappings
|-- docs/
|   |-- api_usage.md              # Development API tokens and cost
|   |-- augmentation_quality.md   # Aggregate generation and corpus counts
|   |-- domain_sources.md         # Domain provenance and license statistics
|   |-- prompt_manifest.md        # Prompt versions and hashes
|   |-- reproducibility.md        # Release and non-redistribution scope
|   |-- statistical_stability.md  # Reported post-hoc results
|   `-- augmentation_audit_template.csv
|-- ppa/
|   |-- audit.py                  # Sample and summarize a local author audit
|   |-- extract.py                # Extract four negative-label subsets
|   |-- generate.py               # Generate and screen local PPA candidates
|   |-- induce.py                 # Per-sample analysis and pattern induction
|   |-- inventory.json            # 21 patterns and five operations
|   `-- prompts/                  # Induction and augmentation prompts
|-- prompts/                      # Instruction-guided predictor prompts
|-- requirements.txt
`-- requirements-vlm.txt
```

## Installation

```bash
git clone https://github.com/WUfal/NLPCC-sharetask10.git
cd NLPCC-sharetask10
python -m pip install -r requirements.txt
```

Install `requirements-vlm.txt` together with a compatible LLaMA-Factory
environment only for local VLM training or inference.

## PPA Pattern Induction

The induction pipeline operates on a local copy of the official training data.
Extract the four negative labels:

```bash
python ppa/extract.py \
  --input path/to/train.jsonl \
  --output-dir outputs/negatives
```

Set the commercial API credentials in the process environment; credentials
must not be stored in source files.

```bash
export OPENAI_API_KEY=your-key
export OPENAI_MODEL=your-model-id
```

Generate sentence-level analyses, then consolidate them into reusable pattern
specifications:

```bash
python ppa/induce.py reasons \
  --input-dir outputs/negatives \
  --output-dir outputs/reasons \
  --image-dir path/to/images \
  --allow-data-upload

python ppa/induce.py patterns \
  --input-dir outputs/reasons \
  --output-dir outputs/patterns \
  --allow-data-upload
```

`ppa/inventory.json` records the 21 induced pattern names and their mapping to
five reusable operations. The exact released generation prompt snapshots are
in `ppa/prompts/`. Actual generated Markdown and JSONL artifacts are not
redistributed.

## PPA Candidate Generation

Candidate generation uses a local source file and a separate JSONL plan. Each
plan row identifies a source paragraph, a zero-based Supported sentence index,
and either one fine-grained pattern or one reusable operation:

```json
{"job_id":"pattern-1","source_id":"local-source-id","sentence_index":0,"pattern":"document_reference_shift"}
{"job_id":"operation-1","source_id":"local-source-id","sentence_index":1,"operation":"scope_broadening"}
```

Run Pattern-Level Instantiation with a pattern plan:

```bash
python ppa/generate.py \
  --strategy pattern \
  --input path/to/local_supported_sources.jsonl \
  --plan path/to/pattern_plan.jsonl \
  --output-dir outputs/pattern_generation \
  --image-dir path/to/images \
  --allow-data-upload
```

Use `--strategy operation` with an operation plan. Scaled Operation PPA uses
`--strategy scaled_operation` and a larger plan under the same five-operation
inventory. Domain PPA uses `--strategy domain` with locally obtained
cross-domain Supported sources.

The script checks source-sentence identity, generated schema, target-label and
operation consistency, local edit structure, and operation-specific boundary
conditions. It writes `keep`, `review`, `drop`, and `error` decisions to a
local report; only `keep` rows enter `accepted.jsonl`. Review rows require
human inspection and are not silently accepted.

To prepare a local stratified audit sheet, provide one or more accepted PPA
corpora, choose an available metadata field for stratification, and then
summarize the completed judgments:

```bash
python ppa/audit.py sample \
  --input pattern=path/to/pattern_accepted.jsonl \
  --input operation=path/to/operation_accepted.jsonl \
  --input scaled_operation=path/to/scaled_operation_accepted.jsonl \
  --input domain=path/to/domain_accepted.jsonl \
  --stratify-by target_label \
  --per-stratum 5 \
  --seed 20260813 \
  --output outputs/augmentation_audit.csv

python ppa/audit.py summarize \
  --input outputs/augmentation_audit.csv \
  --output outputs/augmentation_audit.json
```

The three yes/no criterion fields record target-label realization, non-target
content preservation, and absence of an additional error. The mutually
exclusive `decision` field records `clearly_valid`, `boundary_ambiguous`, or
`recommended_removal`. The paper's balanced 25-per-strategy audit and aggregate
results are documented in [`docs/augmentation_quality.md`](docs/augmentation_quality.md).
The audit is single-author, so the report does not compute inter-annotator
agreement.

The `--allow-data-upload` flag is mandatory because the configured endpoint
may receive claims, captions, images, and derived analyses. Check the endpoint
and dataset policies before use.

## Dataset Statistics

Recompute Table 1-style aggregate counts from local task-format or ShareGPT
corpora without printing any source text:

```bash
python data_stats.py \
  --input Base=path/to/base.jsonl \
  --input Pattern-PPA=path/to/pattern_ppa.jsonl \
  --input Operation-PPA=path/to/operation_ppa.jsonl \
  --input Scaled-Operation-PPA=path/to/scaled_operation_ppa.jsonl \
  --input Domain-PPA=path/to/domain_ppa.jsonl \
  --json-output outputs/dataset_stats.json \
  --markdown-output outputs/dataset_stats.md
```

For the PPA rows reported in the paper, pass the augmentation-only corpora,
not the merged local-training files. Candidate acceptance and rejection counts
remain available in each `ppa/generate.py` `report.json`.

## Local VLM Training and Inference

Place `configs/dataset_info.json` and the locally constructed ShareGPT-format
corpora in one private data directory. The expected filenames are
`base_train.jsonl`, `pattern_train.jsonl`, `operation_train.jsonl`,
`scaled_operation_train.jsonl`, and `domain_train.jsonl`. Each PPA file contains
the 3,000-paragraph training split combined with the accepted augmentations for
that view; the Base file contains only the training split.

Run the checked LLaMA-Factory entry point for each local predictor:

```bash
DATASET_DIR=path/to/private_training_data \
MODEL_PATH=path/to/Qwen3-VL-8B-Instruct \
bash train.sh pattern
```

Valid variants are `base`, `pattern`, `operation`, `scaled_operation`, and
`domain`. The script validates the ShareGPT records, image paths, image-token
counts, and assistant targets before generating a path-resolved YAML under
`outputs/`. It uses the shared 4-bit QLoRA recipe in
`configs/qwen3_vl_qlora.yaml`; set `LLAMAFACTORY_DIR` only when
`llamafactory-cli` is not launched from an installed environment.

Run a trained Qwen3-VL LoRA adapter on local multimodal records:

```bash
python vlm_predict.py \
  --base-model path/to/Qwen3-VL-8B-Instruct \
  --adapter path/to/lora_adapter \
  --input path/to/unlabeled_records.jsonl \
  --image-dir path/to/images \
  --output outputs/pattern.jsonl
```

The inference script ignores assistant messages and writes only `id` and the
ordered sentence-level `labels`.

## Instruction-Guided LLM Inference

Run the Boundary-aware and Compact-criteria predictors separately. The input
must contain evidence in an unlabeled user message, sentence text under
`sentences` or `sentence_label`, and optional image paths under `images`.
Gold labels and assistant messages are never read for inference.

```bash
python api_predict.py \
  --predictor boundary \
  --input path/to/unlabeled_records.jsonl \
  --image-dir path/to/images \
  --output outputs/boundary.jsonl \
  --allow-data-upload

python api_predict.py \
  --predictor criteria \
  --input path/to/unlabeled_records.jsonl \
  --image-dir path/to/images \
  --output outputs/criteria.jsonl \
  --allow-data-upload
```

Prompt versions and SHA-256 hashes are listed in
[`docs/prompt_manifest.md`](docs/prompt_manifest.md).
Development-set token usage and cost are reported in
[`docs/api_usage.md`](docs/api_usage.md).

## Ensemble Inference

Place the seven JSONL prediction files in one directory using the filenames in
`configs/ensemble.json`. Every record must contain an `id` and an ordered
sentence-level `labels` list.

Run final Class-Weighted Ensemble Inference:

```bash
python ensemble.py vote \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --output outputs/ensemble.jsonl
```

The local-only result uses equal voting over Base Training and the four PPA
predictors:

```bash
python ensemble.py vote \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --local-only \
  --output outputs/local_only.jsonl
```

Ordinary equal voting over all seven predictors is available with
`--unweighted`. To replay selection over the five recorded class-weight
candidate vectors:

```bash
python ensemble.py search \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --gold path/to/dev_gold.jsonl \
  --report outputs/ensemble_search.json
```

## Statistical Stability

`statistics.py` implements the post-hoc paragraph-level paired bootstrap and
paired randomization analyses used for development-set comparisons. Commands
and interpretation are documented in
[`docs/reproducibility.md`](docs/reproducibility.md); reported results are in
[`docs/statistical_stability.md`](docs/statistical_stability.md).

## Data and Licensing

This repository does not contain the official dataset, cross-domain source
corpus, article text or images, generated PPA datasets, model checkpoints, or
development/test predictions. Users must obtain each source from its original
provider and follow its terms.

Aggregate Domain PPA provenance and license counts are provided in
[`docs/domain_sources.md`](docs/domain_sources.md). Aggregate augmentation
counts and the current audit status are reported in
[`docs/augmentation_quality.md`](docs/augmentation_quality.md). See
[`docs/reproducibility.md`](docs/reproducibility.md) for the full release scope.

## Citation

```bibtex
@misc{cai2026sciencejudge,
  author       = {Chuhai Cai and Xin Chen and Min Yang and Feng Jiang},
  title        = {ScienceJudge: Pattern Perturbation Augmentation for
                  Sentence-Level Scientific Claim Verification},
  year         = {2026},
  howpublished = {NLPCC 2026 Shared Task 10, Track 1}
}
```

The entry will be updated when the official proceedings metadata is available.
