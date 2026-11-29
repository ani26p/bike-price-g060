"""Check for a leaking column in train.csv (data problem: leaking_column).

A leaking column is only filled in AFTER the event (the sale), so it secretly
contains the answer. Two signs:
  1. It is missing from holdout_features.csv (not known at prediction time).
  2. It agrees almost exactly with the target.
"""
import sys

import pandas as pd

TARGET = "resale_thousand_rs"
NON_FEATURES = {"record_id", "date", TARGET}


def find_leaks(train, holdout, corr_threshold=0.98):
    """Return a DataFrame describing every candidate leaking column."""
    rows = []
    numeric = train.select_dtypes("number").columns
    for col in train.columns:
        if col in NON_FEATURES:
            continue
        missing_in_holdout = col not in holdout.columns
        corr = None
        mean_abs_diff = None
        if col in numeric:
            corr = train[col].corr(train[TARGET])
            mean_abs_diff = (train[col] - train[TARGET]).abs().mean()
        high_corr = corr is not None and abs(corr) >= corr_threshold
        rows.append(
            {
                "column": col,
                "missing_in_holdout": missing_in_holdout,
                "corr_with_target": corr,
                "mean_abs_diff_to_target": mean_abs_diff,
                "is_leak": missing_in_holdout and high_corr,
            }
        )
    return pd.DataFrame(rows)


def main(train_path="data/raw/train.csv", holdout_path="data/raw/holdout_features.csv"):
    train = pd.read_csv(train_path)
    holdout = pd.read_csv(holdout_path)
    report = find_leaks(train, holdout)
    print(report.to_string(index=False))
    leaks = report.loc[report["is_leak"], "column"].tolist()
    if leaks:
        print(f"\nleaking_column: present=True, column={leaks[0]}")
    else:
        print("\nleaking_column: present=False")
    return leaks


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*args)