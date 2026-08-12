# Commercial API Usage

The retained experiment configuration records the commercial model identifier
as `gpt-5.5`, reported as GPT-5.5 in the paper. The two instruction-guided
predictors were run in June 2026; the later base-prompt comparison was completed
in July 2026.

The following counts cover inference over the 333-paragraph local development
split. Costs use the pricing in effect at the time of access.

| Predictor | Input tokens | Output tokens | Estimated cost |
|---|---:|---:|---:|
| GPT-5.5 (Base) | 0.40M | 0.22M | $8.53 |
| Boundary-aware API Predictor | 1.61M | 0.20M | $14.01 |
| Compact-criteria API Predictor | 2.99M | 0.20M | $20.84 |
| **Total** | **5.00M** | **0.62M** | **$43.38** |

These figures do not include PPA pattern induction, augmentation generation,
or official test inference. The API predictors received only the task claims,
evidence bundles, and released prompts; web search, live retrieval, and other
external information were not used during inference.
