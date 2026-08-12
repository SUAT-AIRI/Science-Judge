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

- One preserved Pattern construction run retained 397 minimally rewritten
  negatives under per-pattern quotas and paired each with its Supported source.
  Its merge log also records 510 rejected or failed candidates and 412 valid
  candidates excluded after quota caps, together with 80 Supported boundary
  controls. This process log is not a one-to-one accounting of the final
  800-paragraph paper corpus.
- Operation construction retained 500 examples, 100 for each of the five
  operators. Its merge log records 59 rejected candidates and 109 additional
  valid candidates excluded by operation caps.
- Scaled Operation construction retained 2,500 examples, 500 per operator,
  while preserving the same operator inventory and checks.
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
quota selection and the unfinished author audit are reported separately rather
than reconstructed from the final corpora.

## Human Audit

`augmentation_audit_template.csv` defines the fields for the single-author
stratified audit. `ppa/audit.py sample` draws local strategy-by-label strata,
and `ppa/audit.py summarize` reports designated-label correctness, non-target
content preservation, absence of additional errors, and the joint pass rate.
No audit percentage is reported here until the annotations are completed; the
repository does not infer audit outcomes from automatic filters. Because only
one author conducts this audit, inter-annotator agreement is not applicable.
