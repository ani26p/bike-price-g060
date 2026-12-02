
import pandas as pd
import json
import argparse

def check_spelling_variants(train, later):

    common_columns = [
        col for col in train.columns
        if col in later.columns
    ]

    results = {}

    for col in common_columns:

        if not (
            pd.api.types.is_object_dtype(train[col])
            or pd.api.types.is_string_dtype(train[col])
            or pd.api.types.is_object_dtype(later[col])
            or pd.api.types.is_string_dtype(later[col])
        ):
            continue

        train_values = train[col].dropna().astype(str).str.strip()
        later_values = later[col].dropna().astype(str).str.strip()

        combined = pd.concat(
            [train_values, later_values],
            ignore_index=True
        )

        normalized = combined.str.casefold()

        variants = {}

        for value in normalized.unique():

            spellings = sorted(
                combined[normalized == value].unique().tolist()
            )

            if len(spellings) > 1:
                variants[value] = spellings

        if variants:

            counts = train_values.value_counts()
            true_levels = {}

            for key, spellings in variants.items():

                candidates = counts[
                    counts.index.isin(spellings)
                ]

                true_levels[key] = (
                    candidates.index[0]
                    if not candidates.empty
                    else None
                )

            results[col] = {
                "variants": variants,
                "true_levels": true_levels,
                "train_value_counts": counts.to_dict(),
                "later_value_counts": later_values.value_counts().to_dict()
            }

    return {
        "present": bool(results),
        "columns": results
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("train_csv")
    parser.add_argument("later_csv")
    args = parser.parse_args()

    train = pd.read_csv(args.train_csv)
    later = pd.read_csv(args.later_csv)

    result = check_spelling_variants(train, later)

    print(json.dumps(result, indent=4, default=str))
