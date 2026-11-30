
import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn


MODEL_NAME = "BikePriceModel"


def register_best_model(run_id):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    model_uri = f"runs:/{run_id}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    client = mlflow.MlflowClient()

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=registered_model.version
    )

    model = mlflow.sklearn.load_model(model_uri)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")

    print("Model registered successfully!")
    print("Model name:", MODEL_NAME)
    print("Model version:", registered_model.version)
    print("Champion alias: champion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    register_best_model(args.run_id)
