"""Load the model that MLflow logged and predict ONE title live (Amna).

This proves the logged model is complete: it is loaded from MLflow only
(not from models/final_model.pt) and used on a brand-new title.

Steps:
  1. find the final run in MLflow (the newest run tagged stage=final)
  2. load the network (mlflow.pytorch.load_model) and the preprocessor that was
     saved next to it, so a raw title is scaled/encoded exactly like in training
  3. raw title -> preprocessor -> tensor [1, n_features] -> model -> logit
     -> sigmoid -> probability of "highly rated"

Run (from the project root):
  python -m src.load_model                  # built-in example title
  python -m src.load_model --row 7          # row 7 of data/test.csv (shows the true label too)
  python -m src.load_model --json '{"runtime": 120, "release_year": 2024, ...}'
  python -m src.load_model --run-id <id>    # a specific run instead of the newest final run
"""
from __future__ import annotations

import argparse
import json

import joblib
import mlflow
import mlflow.pytorch
import pandas as pd
import torch

from src.config import ALL_FEATURES, GENRE_FEATURES, TARGET, TEST_PATH
from src.tracking import EXPERIMENT_NAME, MODEL_ARTIFACT_PATH, setup_mlflow

THRESHOLD = 0.5      # same cut-off as results.py: probability >= 0.5 -> "highly rated"

# A made-up title. Any feature left out is filled in by the preprocessor (imputed).
EXAMPLE_TITLE = {
    "runtime": 118, "release_year": 2023,
    "log_vote_count": 5.2, "log_popularity": 3.1,      # log(1 + votes), log(1 + popularity)
    "media_type": "movie", "original_language": "en", "main_country": "US",
    "genre_drama": 1, "genre_thriller": 1, "genre_crime": 1,
}


def find_final_run_id() -> str:
    """Newest run tagged stage=final in this project's experiment."""
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME],
                              filter_string="tags.stage = 'final'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if runs.empty:
        raise SystemExit("No final run in MLflow yet. Run first:\n"
                         "  python -m src.tracking --trials 30\n"
                         "  python -m src.results --track")
    return runs.iloc[0]["run_id"]


def load_from_mlflow(run_id: str | None = None):
    """Return (model, preprocessor, run_id), everything read from MLflow."""
    setup_mlflow()
    run_id = run_id or find_final_run_id()
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/{MODEL_ARTIFACT_PATH}",
                                      map_location="cpu")
    pre_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="preprocessor/preprocessor.joblib")
    preprocessor = joblib.load(pre_path)
    try:
        model.eval()                              # Dropout OFF for predictions
    except NotImplementedError:
        pass          # newer MLflow stores an exported graph: already saved in eval mode
    return model, preprocessor, run_id


def predict_title(model, preprocessor, title: dict) -> dict:
    """Raw title (a dict of the input features) -> probability and label."""
    row = pd.DataFrame([title]).reindex(columns=ALL_FEATURES)   # missing -> NaN
    row[GENRE_FEATURES] = row[GENRE_FEATURES].fillna(0)         # no genre flag given = 0
                                                                # (numbers/categories are imputed)
    x = torch.tensor(preprocessor.transform(row), dtype=torch.float32)   # [1, n_features]
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    return {"probability_high": round(prob, 3),
            "prediction": "highly rated (>= 8)" if prob >= THRESHOLD else "not highly rated",
            "input_shape": tuple(x.shape)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one title with the MLflow-logged model")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--row", type=int, default=None, help="use this row of data/test.csv")
    parser.add_argument("--json", default=None, help="a title as a JSON object")
    args = parser.parse_args()

    true_label = None
    if args.json:
        title = json.loads(args.json)
    elif args.row is not None:
        test = pd.read_csv(TEST_PATH)
        title = test.iloc[args.row].drop(TARGET).to_dict()
        true_label = int(test.iloc[args.row][TARGET])
    else:
        title = EXAMPLE_TITLE

    model, preprocessor, run_id = load_from_mlflow(args.run_id)
    print(f"Loaded model from MLflow run {run_id}")
    print("Title:", {k: v for k, v in title.items() if not (k.startswith("genre_") and v == 0)})
    out = predict_title(model, preprocessor, title)
    print(f"\nModel input shape : {out['input_shape']}")
    print(f"P(highly rated)   : {out['probability_high']}")
    print(f"Prediction        : {out['prediction']}")
    if true_label is not None:
        print(f"True label        : {'highly rated' if true_label else 'not highly rated'}")


if __name__ == "__main__":
    main()
