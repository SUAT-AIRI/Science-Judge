# Post-hoc Statistical Stability

We use 10,000 paragraph-level paired bootstrap samples and 10,000 paired
randomization samples with seed `20260813`. The resampling unit is a complete paragraph, preserving
sentence dependence and the Paragraph Exact Match unit. P-values are adjusted
jointly with Holm's procedure.

| Comparison | Score difference | Bootstrap 95% CI | Randomization p | Holm p |
|---|---:|---:|---:|---:|
| Pattern PPA - Base Training | 0.02770 | [-0.00511, 0.06176] | 0.1060 | 0.2120 |
| ScienceJudge - Base Training | 0.05684 | [0.02428, 0.09042] | 0.0010 | 0.0030 |
| Class-weighted - unweighted | 0.00580 | [-0.00362, 0.01811] | 0.4101 | 0.4101 |

Only the complete ScienceJudge comparison has a bootstrap interval that does
not cross zero. Because the same development split informed system selection,
these are post-hoc stability results rather than independent confirmatory
significance tests.
