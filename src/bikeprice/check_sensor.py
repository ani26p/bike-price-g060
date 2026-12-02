
import pandas as pd
import argparse
import json

def check_stuck_sensor(df, date_column=None):
    date_candidates = [
        "date", "record_date", "created_at",
        "timestamp", "sale_date"
    ]

    if date_column is None:
        for col in df.columns:
            if col.lower() in date_candidates:
                date_column = col
                break

    if date_column is None:
        raise ValueError("Date column not found. Specify date_column.")

    df = df.copy()
    df[date_column] = pd.to_datetime(
        df[date_column], errors="coerce"
    )

    df = df.dropna(subset=[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)

    best = None

    for col in df.select_dtypes(include="number").columns:
        start = 0

        for i in range(1, len(df) + 1):
            same = (
                i < len(df)
                and pd.notna(df[col].iloc[i])
                and pd.notna(df[col].iloc[i - 1])
                and df[col].iloc[i] == df[col].iloc[i - 1]
            )

            if same:
                continue

            end = i - 1
            length = end - start + 1

            if length >= 3:
                candidate = {
                    "column": col,
                    "value": df[col].iloc[start],
                    "run_length": length,
                    "first_date": str(df[date_column].iloc[start]),
                    "last_date": str(df[date_column].iloc[end])
                }

                if best is None or length > best["run_length"]:
                    best = candidate

            start = i

    return {
        "present": best is not None,
        "details": best
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--date-column", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    result = check_stuck_sensor(df, args.date_column)

    print(json.dumps(result, indent=4, default=str))
