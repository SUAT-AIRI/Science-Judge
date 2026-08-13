# Prompt Manifest

The repository releases the prompt templates, not model outputs or task data.
All labeled few-shot examples and construction summaries embedded in these
snapshots were derived from the official training split; no development- or
test-set records or labels are included.

| File | Paper component | Experiment version | SHA-256 |
|---|---|---|---|
| `prompts/boundary_aware.txt` | Boundary-aware predictor | v19 | `984779f62f68d69acae080ed7ac8ac0bd22bfcd489d1896c4a3ecbb1f9780d7d` |
| `prompts/compact_criteria.txt` | Compact-criteria predictor | v9 | `cf5a4c9081df1a561cfac84bd2c610bd9c8936681b47697ffe16fde79ba63156` |
| `ppa/prompts/pattern_generation.txt` | Pattern-Level Instantiation | data7 generation run | `d23976daaf0c1ccd2bc0a9781596d8b6792c643efc4f5281315fe989a7e8464a` |
| `ppa/prompts/operation_generation.txt` | Operation-Level Abstraction | data10 generation run | `a44a41a1c1dc4287717a103dd72ace25b60a424564b42cf4e3b7cfd3a52074ea` |

The files were copied from the prompt snapshots associated with the reported
runs. They contain no API credentials, development/test record identifiers, or
generated prediction files. The generation snapshots retain their original
construction instructions and few-shot text.
