"""Tracking stage: MLflow logging (Amna).

MLflow is a lab notebook for experiments. For every run it stores:
  params     the settings we chose (lr, dropout, ...)
  metrics    numbers measured, per epoch or at the end (val_loss, val_f1, ...)
  artifacts  files (loss-curve picture, confusion matrix, the model itself)
so any run can be compared with any other, and the best one found again.

Layout used in this project (experiment "netflix-rating-mlp"):
  * ONE run per Optuna trial   -> run name "trial_00", "trial_01", ...   stage=tuning
  * ONE run for the final model -> run name "final_model"                stage=final
    (best hyperparameters, test metrics, loss curve, confusion matrix,
     preprocessor, and the model logged with mlflow.pytorch.log_model)

Where things are stored (both inside the project folder):
  mlflow.db     runs, params and metrics (a small SQLite file)
  mlartifacts/  pictures, preprocessor and models

How the other files use this module:
  python -m src.tracking --trials 30   run the Optuna search, one MLflow run per trial
  python -m src.results --track        final model + test set once, logged to MLflow
  python -m src.tracking --ui          open the MLflow UI (http://127.0.0.1:5000)
  python -m src.load_model             load the logged model and predict one title

The functions below are small on purpose; tune.py / results.py only need to
call them, they do not need to know MLflow.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay

from src.config import PREPROCESSOR_PATH, PROJECT_ROOT

EXPERIMENT_NAME = "netflix-rating-mlp"
DB_PATH = PROJECT_ROOT / "mlflow.db"
ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"
DEFAULT_TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"
MODEL_ARTIFACT_PATH = "model"
FINAL_RUN_NAME = "final_model"


# ---------------------------------------------------------------- setup
def setup_mlflow(tracking_uri: str | None = None, experiment_name: str = EXPERIMENT_NAME,
                 artifact_dir: Path | str | None = None) -> str:
    """Point MLflow at the project's local database and select the experiment.
    Returns the experiment id. Safe to call many times."""
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        location = Path(artifact_dir or ARTIFACT_DIR)
        location.mkdir(parents=True, exist_ok=True)
        exp_id = client.create_experiment(experiment_name, artifact_location=location.as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_name)
    return exp_id


# ---------------------------------------------------------------- params / metrics
def hidden_sizes_from_trial_params(p: dict) -> list:
    """Optuna stores layer sizes as units_l0, units_l1, ...; put them back in a list."""
    return [p[f"units_l{i}"] for i in range(p["n_layers"])]


def log_params(params: dict) -> None:
    """Log hyperparameters. Lists are stored as text ("[32, 128]") and the
    number of layers is added so runs can be filtered on it in the UI."""
    flat = {}
    for k, v in params.items():
        flat[k] = str(list(v)) if isinstance(v, (list, tuple)) else v
    if "hidden_sizes" in params:
        flat["n_layers"] = len(params["hidden_sizes"])
    mlflow.log_params(flat)


def log_epoch_metrics(history: dict) -> None:
    """Log train_loss / val_loss / val_f1 once per epoch, so the UI draws curves.
    step = epoch number (1-based)."""
    for key in ("train_loss", "val_loss", "val_f1"):
        for epoch, value in enumerate(history.get(key, []), start=1):
            mlflow.log_metric(key, float(value), step=epoch)


# ---------------------------------------------------------------- artifacts (pictures)
def log_loss_curve(history: dict, best_epoch: int | None = None,
                   name: str = "loss_curve.png") -> None:
    """Draw train vs validation loss and attach the picture to the current run."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["train_loss"], label="train loss", color="#E50914", lw=2)
    ax.plot(epochs, history["val_loss"], label="validation loss", color="#221F1F", lw=2)
    if best_epoch is None:
        best_epoch = int(np.argmin(history["val_loss"])) + 1
    ax.axvline(best_epoch, color="#888", ls="--", lw=1, label=f"lowest val loss (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _log_figure(fig, name)


def log_confusion_matrix(y_true, y_pred, title: str = "Confusion matrix",
                         name: str = "confusion_matrix.png") -> None:
    """Draw a confusion matrix and attach the picture to the current run."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["not high", "high (>= 8)"],
        cmap="Reds", colorbar=False, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    _log_figure(fig, name)


def _log_figure(fig, name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        fig.savefig(path, dpi=130)
        mlflow.log_artifact(str(path))
    plt.close(fig)


# ---------------------------------------------------------------- the model
def log_model(model, example_input: np.ndarray) -> None:
    """Log the trained network with mlflow.pytorch.log_model.
    The signature (input = [batch, n_features] float32, output = [batch, 1] logits)
    is stored with it, so MLflow knows what the model expects."""
    import torch
    model.eval()
    with torch.no_grad():
        example_output = model(torch.tensor(example_input, dtype=torch.float32)).numpy()
    signature = infer_signature(example_input.astype("float32"), example_output)
    try:                                           # MLflow 3.x
        mlflow.pytorch.log_model(model, name=MODEL_ARTIFACT_PATH, signature=signature,
                                 input_example=example_input.astype("float32"))
    except TypeError:                              # MLflow 2.x
        mlflow.pytorch.log_model(model, artifact_path=MODEL_ARTIFACT_PATH, signature=signature,
                                 input_example=example_input.astype("float32"))


# ---------------------------------------------------------------- one run per Optuna trial
class TrialLogger:
    """Optuna callback: after every trial, write that trial as ONE MLflow run.

        logger = TrialLogger()
        run_study(n_trials=30, callbacks=[logger])
        logger.finish(study)          # marks the best run

    Works for finished AND pruned trials. A pruned trial has no full history,
    so its per-epoch val_f1 comes from the values it reported to Optuna.
    """

    def __init__(self):
        setup_mlflow()
        self.run_ids: dict[int, str] = {}

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        p = trial.params
        with mlflow.start_run(run_name=f"trial_{trial.number:02d}") as run:
            self.run_ids[trial.number] = run.info.run_id
            mlflow.set_tags({"stage": "tuning", "optuna_state": trial.state.name,
                             "optuna_study": study.study_name})
            if "n_layers" in p:
                log_params({"lr": p["lr"], "hidden_sizes": hidden_sizes_from_trial_params(p),
                            "dropout": p["dropout"], "batch_size": p["batch_size"],
                            "weight_decay": p["weight_decay"]})
            history = trial.user_attrs.get("history")
            if history:                                    # finished trial
                log_epoch_metrics(history)
                log_loss_curve(history)
                mlflow.log_metrics({
                    # Optuna's score for this trial (best epoch). A different name from
                    # the per-epoch "val_f1" curve, so the UI table shows THIS number.
                    "best_val_f1": float(trial.value),
                    "best_val_loss": float(trial.user_attrs["best_val_loss"]),
                    "epochs_run": int(trial.user_attrs["epochs_run"]),
                    "n_parameters": int(trial.user_attrs["n_parameters"]),
                })
            else:                                          # pruned trial
                for step, value in sorted(trial.intermediate_values.items()):
                    mlflow.log_metric("val_f1", float(value), step=step + 1)
                mlflow.log_metric("epochs_run", len(trial.intermediate_values))

    def finish(self, study: optuna.Study) -> str:
        """Tag the best trial's run so it is easy to find in the UI. Returns its run id."""
        best = study.best_trial.number
        client = mlflow.MlflowClient()
        client.set_tag(self.run_ids[best], "best_trial", "true")
        return self.run_ids[best]


def run_tracked_study(n_trials: int = 30, max_epochs: int | None = None) -> optuna.Study:
    """Run Khadija's Optuna search with MLflow logging switched on."""
    from src.tune import MAX_EPOCHS, run_study, summarise
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logger = TrialLogger()
    study = run_study(n_trials=n_trials, max_epochs=max_epochs or MAX_EPOCHS,
                      callbacks=[logger])
    logger.finish(study)
    summarise(study)
    print(f"\nLogged {len(study.trials)} runs to MLflow "
          f"(experiment '{EXPERIMENT_NAME}'). Open the UI with:  python -m src.tracking --ui")
    return study


# ---------------------------------------------------------------- the final run
def log_final_run(model, data, params: dict, history: dict, results: dict) -> str:
    """One run for the final model: best params, per-epoch metrics, TEST metrics,
    loss curve, confusion matrix, preprocessor, and the model itself.

    `results` is the dict results.py builds (it holds the test metrics, which
    were measured once). This function only records them; it never touches
    the test set itself. Returns the run id.
    """
    setup_mlflow()
    test = results["test"]
    cm = test["confusion_matrix"]
    # Rebuild y_true / y_pred for the picture from the counts (no test data needed).
    y_true = np.array([0] * (cm["true_negative"] + cm["false_positive"])
                      + [1] * (cm["false_negative"] + cm["true_positive"]))
    y_pred = np.array([0] * cm["true_negative"] + [1] * cm["false_positive"]
                      + [0] * cm["false_negative"] + [1] * cm["true_positive"])

    with mlflow.start_run(run_name=FINAL_RUN_NAME) as run:
        mlflow.set_tag("stage", "final")
        log_params({k: params[k] for k in
                    ("lr", "hidden_sizes", "dropout", "batch_size", "weight_decay")})
        mlflow.log_param("optuna_best_trial", params.get("best_trial_number"))
        log_epoch_metrics(history)
        mlflow.log_metrics({
            "best_epoch": history["best_epoch"],
            "best_val_loss": float(min(history["val_loss"])),
            "optuna_best_val_f1": float(params["best_val_f1"]),
            "test_f1": test["f1"],
            "test_precision": test["precision"],
            "test_recall": test["recall"],
            "test_accuracy": test["accuracy"],
            "project2_rf_test_f1": results["project2_random_forest_test_f1"],
            "n_parameters": model.n_parameters(),
        })
        log_loss_curve(history, best_epoch=history["best_epoch"])
        log_confusion_matrix(y_true, y_pred, title="Test set confusion matrix (MLP)")
        if PREPROCESSOR_PATH.exists():
            mlflow.log_artifact(str(PREPROCESSOR_PATH), artifact_path="preprocessor")
        example = data.val_loader.dataset.X[:5].numpy()    # validation rows, not test
        log_model(model, example)
        return run.info.run_id


# ---------------------------------------------------------------- UI
def launch_ui(port: int = 5000) -> None:
    """Start the MLflow UI on this project's database (Ctrl+C to stop)."""
    cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", DEFAULT_TRACKING_URI,
           "--port", str(port)]
    print("Starting MLflow UI:", " ".join(cmd))
    print(f"Open http://127.0.0.1:{port} in the browser.")
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLflow tracking for Project 3")
    parser.add_argument("--trials", type=int, default=30,
                        help="run the Optuna search with one MLflow run per trial")
    parser.add_argument("--ui", action="store_true", help="open the MLflow UI instead")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    if args.ui:
        launch_ui(args.port)
    else:
        run_tracked_study(args.trials)