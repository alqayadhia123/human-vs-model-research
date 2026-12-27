# Submission gate

The submission gate validates the exact competition schema, row identity and order,
unique IDs, nulls, finite probabilities, and the [0, 1] range. It then checks
explicitly reviewed out-of-fold (OOF) evidence recorded in the SQLite
`submissions` table.

## Safety contract

- This gate only stages an immutable candidate under a separate candidates directory.
- It never overwrites `submission.csv`, changes the competition's canonical file,
  merges branches, or sends a Kaggle submission.
- `promoted_to_main` remains `0`; acceptance means **candidate staged**, not
  production promotion or competition submission.
- OOF evidence must be independently reviewed. Set `oof_verified=1` only after
  confirming the protocol, training-only inputs, selection independence, defined
  pair coverage, and the protocol SHA-256. The code does not infer these facts.
- The OOF score is a gate input, not proof that the provisional score equals the
  official competition metric.

## SQLite migration

The existing SQLite database must already contain a `submissions` table with an
`id` column. Run `add_cols(connection)` to apply additive columns. The migration
fails closed if the table is absent; it does not create an assumed database schema.

## Example

```python
from dal_turing.submission_gate import stage_candidate

ok, blockers, report = stage_candidate(
    conn,
    sub_id=1,
    path="artifacts/submission/submission.csv",
    sample_path="data/raw/sample_submission.csv",
    current_best_score=0.51,
    margin=0.002,
    candidate_dir="artifacts/candidates",
)
print({"accepted_candidate": ok, "blockers": blockers, "report": report})
```

The default expected row count is 71,118. Pass `n_rows=None` only when validating
a deliberately smaller isolated test fixture; do not use that override for the
competition submission.
