
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/model.joblib")
INPUT_PATH = Path("data/raw/holdout_features.csv")
OUTPUT_PATH = Path("predictions/holdout_predictions.csv")

FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owners",
    "service_records",
    "accidents",
    "brand_tier",
    "city_zone",
]


def main():
    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(INPUT_PATH)

    X = df[FEATURE_COLUMNS]

    predictions = model.predict(X)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame({
        "record_id": df["record_id"],
        "prediction": predictions
    })

    result.to_csv(OUTPUT_PATH, index=False)

    print("Predictions generated successfully!")
    print("Total predictions:", len(result))
    print("Saved to:", OUTPUT_PATH)
    print(result.head())


if __name__ == "__main__":
    main()
