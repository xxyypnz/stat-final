from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def resolve_submission_path(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return path

    candidates = [
        Path("output/submission.csv"),
        Path("outputs/submission.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "submission.csv not found. Tried: output/submission.csv, outputs/submission.csv"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count how many rows in submission.csv are predicted as class 0."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to submission.csv. If omitted, tries output/submission.csv then outputs/submission.csv.",
    )
    args = parser.parse_args()

    submission_path = resolve_submission_path(args.path)
    df = pd.read_csv(submission_path)

    prob_cols = [str(i) for i in range(6)]
    missing_cols = [col for col in prob_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Expected probability columns {prob_cols}, but missing columns: {missing_cols}"
        )

    pred_class = df[prob_cols].idxmax(axis=1).astype(int)
    class0_count = int((pred_class == 0).sum())
    total_count = int(len(df))
    class0_ratio = class0_count / total_count if total_count else 0.0

    print(f"Submission file: {submission_path}")
    print(f"Total rows: {total_count}")
    print(f"Predicted class 0 rows: {class0_count}")
    print(f"Predicted class 0 ratio: {class0_ratio:.4%}")


if __name__ == "__main__":
    main()
