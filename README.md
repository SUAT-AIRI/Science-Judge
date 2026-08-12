# ScienceJudge

Reference code for the ScienceJudge shared-task system. The repository
contains the Pattern Perturbation Augmentation (PPA) induction scripts,
the API client used by those scripts, and the seven-predictor
Class-Weighted Ensemble Inference implementation.

## Contents

- `ppa/extract.py`: extracts the four negative labels from the official
  Track 1 JSONL file.
- `ppa/induce.py`: generates sentence-level error analyses and
  label-specific pattern summaries through an OpenAI-compatible API.
- `ppa/prompts/`: prompts used for reason extraction and pattern
  consolidation.
- `ensemble.py`: validates seven predictor files, performs hard-label
  voting, and searches the disclosed class-weight grid.
- `configs/ensemble.json`: predictor order, class weights, tie order, and
  search space.

The repository does not include the official dataset, cross-domain source
corpus, images, generated JSONL files, model checkpoints, or prediction
outputs. These files are ignored by `.gitignore`.

## Setup

```bash
python -m pip install -r requirements.txt
```

For API-based pattern induction, set the credentials and model name in
the process environment. The client does not read credentials from the
repository.

```bash
set OPENAI_API_KEY=your-key
set OPENAI_MODEL=your-model-id
```

Use an API endpoint only after checking its data-handling policy. The
induction commands require `--allow-data-upload` because claims, evidence,
captions, images, and derived analyses may be sent to the configured
endpoint.

## PPA induction

Extract negative-label records from a local copy of the official training
file:

```bash
python ppa/extract.py --input path/to/train.jsonl
```

Generate one reason for each unique negative sentence:

```bash
python ppa/induce.py reasons \
  --input-dir outputs/negatives \
  --output-dir outputs/reasons \
  --image-dir path/to/images \
  --allow-data-upload
```

Consolidate the reasons into label-specific pattern summaries:

```bash
python ppa/induce.py patterns \
  --input-dir outputs/reasons \
  --output-dir outputs/patterns \
  --allow-data-upload
```

## Ensemble inference

Place seven JSONL prediction files in one directory with the filenames
listed in `configs/ensemble.json`. Each record must contain an `id` and a
sentence-level `labels` list.

Produce class-weighted predictions:

```bash
python ensemble.py vote \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --output outputs/ensemble.jsonl
```

Search the disclosed development-set grid, using a local gold file:

```bash
python ensemble.py search \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --gold path/to/dev_gold.jsonl \
  --report outputs/ensemble_search.json
```

The implementation uses seven equal-strength hard-label votes and
class-specific multipliers. It does not use model-level weights or
prediction probabilities.
