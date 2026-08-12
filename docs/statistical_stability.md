# Post-hoc Statistical Stability

We use 10,000 paragraph-level paired bootstrap samples and 10,000 paired
randomization samples. The resampling unit is a complete paragraph, preserving
sentence dependence and the Paragraph Exact Match unit. P-values are adjusted
jointly with Holm's procedure.

| Comparison | Score difference | Bootstrap 95% CI | Randomization p | Holm p |
|---|---:|---:|---:|---:|
| Pattern PPA - Base Training | 0.02770 | [-0.00677, 0.06130] | 0.1069 | 0.2138 |
| ScienceJudge - Base Training | 0.05684 | [0.02431, 0.09134] | 0.00050 | 0.00150 |
| Class-weighted - unweighted | 0.00580 | [-0.00353, 0.01850] | 0.4077 | 0.4077 |

Only the complete ScienceJudge comparison has a bootstrap interval that does
not cross zero. Because the same development split informed system selection,
these are post-hoc stability results rather than independent confirmatory
significance tests.
