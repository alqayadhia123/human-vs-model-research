"""Strict validation for the official competition submission format."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SCORE_COLUMNS = ["synthetic", *(f"G{i}" for i in range(1, 10))]
EXPECTED_COLUMNS = ["row_id", *SCORE_COLUMNS]


def validate_submission(
    submission_path: str | Path,
    sample_path: str | Path,
    *,
    strict_order: bool = True,
) -> dict:
    sub = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_path)

    if list(sample.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Official sample schema mismatch: expected {EXPECTED_COLUMNS}, got {list(sample.columns)}"
        )
    if list(sub.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Submission schema mismatch: expected {EXPECTED_COLUMNS}, got {list(sub.columns)}")
    if len(sub) != len(sample):
        raise ValueError(f"Row count mismatch: submission={len(sub)}, sample={len(sample)}")
    if sub["row_id"].isna().any() or sub["row_id"].duplicated().any():
        raise ValueError("row_id must be non-null and unique")
    if sample["row_id"].isna().any() or sample["row_id"].duplicated().any():
        raise ValueError("sample row_id must be non-null and unique")

    if strict_order:
        if not sub["row_id"].equals(sample["row_id"]):
            raise ValueError("row_id values or order differ from sample_submission.csv")
    elif set(sub["row_id"]) != set(sample["row_id"]):
        raise ValueError("submission row_id set differs from sample_submission.csv")

    scores = sub[SCORE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    values = scores.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All prediction scores must be finite numeric values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("All prediction scores must be in [0, 1]")

    return {
        "valid": True,
        "rows": int(len(sub)),
        "columns": list(sub.columns),
        "score_min": float(values.min()) if values.size else None,
        "score_max": float(values.max()) if values.size else None,
        "generator_scores_sum_to_one_required": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission")
    parser.add_argument("sample")
    args = parser.parse_args()
    print(validate_submission(args.submission, args.sample))


if __name__ == "__main__":
    main()
