# [NLPCC 2026] ScienceJudge: Pattern Perturbation Augmentation for Sentence-Level Scientific Claim Verification

Official code repository for our NLPCC 2026 Shared Task 10 Track 1
system, **ScienceJudge**.

ScienceJudge verifies each sentence in an AI-generated scientific
paragraph against a multimodal evidence bundle. It uses Pattern
Perturbation Augmentation (PPA) to construct controlled hard negatives,
then combines complementary local vision-language and
instruction-guided LLM predictors through Class-Weighted Ensemble
Inference.

## News

- **[NLPCC 2026]:** ScienceJudge ranked 1st on the official Track 1
  leaderboard.

## Method

PPA models reporting errors as recurring, label-specific transformations
of evidence--claim relations. The released implementation includes:

- **Pattern-level instantiation:** preserves fine-grained error patterns;
- **Operation-level abstraction:** reuses relation-changing operations
  across compatible contexts;
- **Cross-domain transfer:** applies induced operations to additional
  scientific domains.

The ensemble implementation combines seven hard-label predictors: five
local predictors trained with Base Training, Pattern PPA, Operation PPA,
Scaled Operation PPA, and Domain PPA, together with two
instruction-guided LLM predictors.

## Results

On the fixed local development set, ScienceJudge achieves an official
average score of **0.8692**, improving over Base Training (**0.8124**).
The submitted system ranked 1st on the official NLPCC 2026 Shared
Task 10 Track 1 leaderboard with a final score of **0.6890**.

## Repository Layout

```text
sciencejudge/
|-- api_client.py          # OpenAI-compatible multimodal API client
|-- ensemble.py            # Seven-predictor ensemble and weight search
|-- configs/
|   `-- ensemble.json      # Predictor order, weights, and search space
|-- ppa/
|   |-- extract.py         # Extract four negative labels from JSONL
|   |-- induce.py          # Generate reasons and summarize patterns
|   `-- prompts/           # Reason and pattern-induction prompts
|-- requirements.txt
`-- README.md
```

## Installation

```bash
git clone https://github.com/WUfal/NLPCC-sharetask10.git
cd NLPCC-sharetask10
python -m pip install -r requirements.txt
```

## PPA Pattern Induction

The induction pipeline operates on a local copy of the official
training data. It first extracts the four negative labels:

```bash
python ppa/extract.py \
  --input path/to/train.jsonl \
  --output-dir outputs/negatives
```

Set the API credentials in the process environment. Credentials are not
stored in this repository.

```bash
export OPENAI_API_KEY=your-key
export OPENAI_MODEL=your-model-id
```

Generate sentence-level reasons and consolidate them into reusable
patterns:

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

The `--allow-data-upload` flag is required because the configured API
may receive claims, evidence, captions, images, and derived analyses.
Check the endpoint's data-handling policy before running the commands.

## Ensemble Inference

Place the seven JSONL prediction files in one directory using the
filenames specified in `configs/ensemble.json`. Each record must contain
an `id` and a sentence-level `labels` list.

Run class-weighted inference:

```bash
python ensemble.py vote \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --output outputs/ensemble.jsonl
```

Search the disclosed development-set weight grid:

```bash
python ensemble.py search \
  --config configs/ensemble.json \
  --pred-dir path/to/predictions \
  --gold path/to/dev_gold.jsonl \
  --report outputs/ensemble_search.json
```

## Data and Licensing

The repository does not include the official dataset, cross-domain source
corpus, images, generated JSONL files, model checkpoints, or prediction
outputs. These files are excluded by `.gitignore`. Users must obtain and
use each dataset according to its original terms and licenses.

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

The entry can be updated with the official proceedings metadata when it
becomes available.
