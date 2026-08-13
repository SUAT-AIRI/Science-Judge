# Reproducibility Scope

This repository releases the model-independent pattern-induction workflow,
PPA inventories and prompt snapshots, local and API inference entry points,
training configurations, the seven-predictor hard-label ensemble, and the
paragraph-level statistical-stability analysis.

## Released

- per-sample analysis and pattern-consolidation prompts;
- Pattern-Level and Operation-Level augmentation prompt snapshots;
- the inventory of 21 fine-grained patterns and five reusable operations;
- a plan-driven candidate generator with conservative structural screening and
  aggregate keep/review/drop reports;
- Boundary-aware and Compact-criteria predictor prompts;
- aggregate development-set token usage and commercial API cost;
- the Qwen3-VL 4-bit QLoRA configuration, five corpus mappings, and a checked
  training entry point;
- local VLM and instruction-guided API inference scripts;
- predictor order, equal model-vote rule, class multipliers, tie order, and the
  five recorded class-weight candidate vectors;
- final, unweighted, and five-predictor local-only ensemble modes;
- paired paragraph-level bootstrap and randomization analysis;
- aggregate augmentation counts, Domain provenance, and license statistics;
- a local aggregate-statistics script for task-format and ShareGPT corpora;
- a structured template for the single-author augmentation audit.
- stratified audit sampling and quality-rate summarization code.

## Not Redistributed

- the official shared-task data and images;
- article text, figures, and extracted Domain PPA source samples;
- generated PPA Markdown or JSONL artifacts;
- commercial API outputs containing task or article content;
- model checkpoints and development/test prediction files.

These exclusions reflect dataset terms, article licenses, API data-handling
constraints, and the possibility that shared-task evaluation files remain
restricted. The released scripts accept user-provided local paths to these
artifacts. Aggregate results are reported without reconstructing undisclosed
sample content.

## Augmentation Plans

`ppa/generate.py` separates source records from augmentation plans. A plan
names a local source id, a zero-based Supported sentence index, and a released
pattern or operation. Pattern, Operation, Scaled Operation, and Domain PPA
share the same execution path; scale is controlled by the number of planned
operation realizations, while domain transfer is controlled by the source
corpus. Generated records and reports remain local and are excluded by
`.gitignore`.

## Ensemble Scope

Each of the seven predictors contributes one hard-label vote. The selected
multiplier for a class is applied to that class's aggregate vote count; there
are no predictor-specific reliability weights. `configs/ensemble.json`
contains the selected vector and the five recorded candidate vectors that can
be replayed by `ensemble.py search`. It does not claim a larger Cartesian grid
that was not retained with the experiment artifacts.

## Statistical Stability

Run one or more paired comparisons with:

```bash
python statistics.py \
  --gold path/to/dev_gold.jsonl \
  --compare pattern_vs_base=pattern.jsonl,base.jsonl \
  --compare system_vs_base=sciencejudge.jsonl,base.jsonl \
  --compare weighted_vs_unweighted=sciencejudge.jsonl,unweighted.jsonl \
  --samples 10000 \
  --seed 20260813 \
  --output outputs/statistical_stability.json
```

The script resamples complete paragraphs, preserving sentence dependence and
the Paragraph Exact Match unit. It reports percentile bootstrap intervals for
the official-score difference, two-sided paired-randomization p-values, and
Holm-adjusted p-values across supplied comparisons. Because the same local
development split informed system selection, these results are post-hoc
stability analyses rather than independent confirmatory significance tests.
