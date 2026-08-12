# PPA Prompts

`pattern.txt` and `reason.txt` are the pattern-induction prompts used before
augmentation. The generation prompts are released separately because Pattern
PPA and Operation PPA use different transformation specifications:

- `pattern_generation.txt`: Pattern-Level Instantiation;
- `operation_generation.txt`: Operation-Level Abstraction and its scaled run.

The files contain prompt templates, transformation descriptions, and the
few-shot text embedded in the corresponding experiment prompt snapshot. They
do not contain API outputs or generated datasets. Domain PPA uses the
operation prompt with cross-domain Supported source records obtained
separately under their source licenses.

`../generate.py` composes these snapshots with `../inventory.json`. Its JSONL
plan contains only a local `source_id`, zero-based `sentence_index`, and a
`pattern` or `operation` name. The plan controls which released transformation
is instantiated without embedding source text in repository configuration.
