# Augmentation Quality and Release Scope

The generated claims, article text, images, and API outputs are not
redistributed. This document reports aggregate counts reconstructed from the
training-corpus and generation logs used for the paper.

## Paper Training Corpora

Counts below describe the four augmentation corpora reported in the paper.
They do not include the 3,000-paragraph Base training split.

| Corpus | Supported | Entity | Scope | Contradiction | Causal | Paragraphs |
|---|---:|---:|---:|---:|---:|---:|
| Pattern PPA | 4,950 | 540 | 510 | 300 | 290 | 800 |
| Operation PPA | 2,113 | 200 | 100 | 100 | 100 | 500 |
| Scaled Operation PPA | 10,849 | 1,000 | 500 | 500 | 500 | 2,500 |
| Domain PPA | 3,070 | 180 | 180 | 110 | 170 | 800 |

## Preserved Generation Logs

- One preserved Pattern construction run issued 1,143 API rewriting tasks and
  retained 397 minimally rewritten negatives under per-pattern quotas. Its
  stage-specific merge counters also record 510 not-added records and 412
  quota-excluded records, together with 397 matched Supported pairs and 80
  Supported boundary controls. These counters arise at different pipeline
  stages and are not a one-step acceptance denominator or a one-to-one
  accounting of the final 800-paragraph paper corpus.
- Operation construction logged 668 candidates and retained 500 examples, 100
  for each of the five operators. The other 168 comprise 59 rejected
  candidates and 109 valid candidates excluded by operation caps.
- Scaled Operation construction logged 6,038 generation attempts and retained
  2,500 examples, 500 per operator, after structural filtering,
  deduplication, source caps, and operation quotas.
- One preserved Domain construction run issued 700 negative-generation jobs. It retained 632
  negatives and rejected 68 abstained or invalid outputs, for a pre-packaging
  acceptance rate of 90.3%. Together with 200 Supported controls, this log
  contains 832 intermediate records; the paper reports the subsequently used
  800-paragraph corpus.

The Pattern and Domain pipeline counts include intermediate controls and quota
selection, so they should not be interpreted as one-step acceptance rates for
the final paper corpora. The repository reports the discrepancy instead of
inferring an undocumented final-selection rule.

## Automatic Checks

All variants apply source-sentence matching, local edit and length checks,
operator-specific structural checks, label-boundary rules, and duplicate
removal. Recorded rejection reasons include missing or unsupported references,
non-local edits, absent scope broadening, unverified direction reversal,
ambiguous mechanism insertion, duplicate source use, and quota overflow.
The released `ppa/generate.py` exposes source, schema, local-edit, and
operation-specific screening decisions as keep/review/drop counts. Historical
quota selection and the author audit are reported separately rather than
reconstructed from the final corpora.

## Human Audit

A single author audited a stratified sample of 200 examples from the additional
500 Scaled Operation examples: 40 examples per operation, sampled with seed
`20260612`. The audit jointly considered whether the edit was local, realized
the target negative label, preserved non-target scientific content, and avoided
an additional error. It assigned one overall quality category per example:

| Operation | Clearly valid | Boundary-ambiguous | Recommended removal |
|---|---:|---:|---:|
| Citation entity swap | 34 | 5 | 1 |
| Neighbor context misbind | 26 | 6 | 8 |
| Scope broadening | 34 | 4 | 2 |
| Comparison direction reversal | 36 | 4 | 0 |
| Appended mechanism clause | 32 | 6 | 2 |
| **Total** | **162 (81.0%)** | **25 (12.5%)** | **13 (6.5%)** |

The three percentages are mutually exclusive audit outcomes, not independent
rates for label correctness and content preservation. The audit is
single-author, so inter-annotator agreement is not available.
