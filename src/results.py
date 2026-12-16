"""Results stage: train the final model with Optuna's best hyperparameters,
score it ONCE on the test set, and show where overfitting starts.

Steps:
  1. read reports/best_params.json (written by tune.py)
  2. train a fresh model with those values on TRAIN, watching VALIDATION loss
     each epoch. We let it run the full MAX_EPOCHS (no early stop) so the loss
     curves show what happens after the best epoch; fit() then restores the
     weights from the best epoch, which is exactly the model early stopping
     would have given us.
  3. evaluate that model on the TEST set once: F1, precision, recall, confusion matrix
  4. compare with Project 2's Random Forest on the same test set

Overfitting: training loss keeps falling (the model memorises the training set),
but validation loss stops falling and starts rising. The epoch with the lowest
validation loss is where overfitting starts; the weights from that epoch are kept.

Run:  python -m src.results
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)

from src.config import MODELS_DIR, P2_TEST_F1, REPORTS_DIR
from src.data import make_loaders, set_seed
from src.model import RatingMLP, make_loss
from src.train import evaluate, fit
from src.tune import BEST_PARAMS_PATH, MAX_EPOCHS

FINAL_MODEL_PATH = MODELS_DIR / "final_model.pt"
RESULTS_PATH = REPORTS_DIR / "results.json"
LOSS_CURVE_PATH = REPORTS_DIR / "loss_curves.png"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrix.png"
THRESHOLD = 0.5          # probability >= 0.5 -> "highly rated"


def load_best_params() -> dict:
    return json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))


def train_final(params: dict, epochs: int = MAX_EPOCHS):
    """Train with the best hyperparameters. Returns (model, history, data)."""
    data = make_loaders(batch_size=params["batch_size"])     # also saves the preprocessor
    set_seed()
    model = RatingMLP(data.n_features, tuple(params["hidden_sizes"]), params["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"],
                                 weight_decay=params["weight_decay"])
    loss_fn = make_loss(data.pos_weight)
    # patience=epochs: never stop early, so the curve shows the overfitting;
    # fit() still returns the weights from the lowest-validation-loss epoch.
    history = fit(model, data.train_loader, data.val_loader, optimizer, loss_fn,
                  epochs=epochs, patience=epochs)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1     # 1-based
    return model, history, data


def test_metrics(model, data) -> dict:
    """The ONE evaluation on the held-out test set."""
    _, y_true, y_prob = evaluate(model, data.test_loader, make_loss(data.pos_weight))
    y_pred = (y_prob >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "f1": round(f1_score(y_true, y_pred), 3),
        "precision": round(precision_score(y_true, y_pred), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "_y_true": y_true, "_y_pred": y_pred,
    }


def plot_loss_curves(history: dict, path=LOSS_CURVE_PATH) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    best = history["best_epoch"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, history["train_loss"], label="train loss", color="#E50914", lw=2)
    ax.plot(epochs, history["val_loss"], label="validation loss", color="#221F1F", lw=2)
    ax.axvline(best, color="#888", ls="--", lw=1)
    ax.annotate(f"best epoch {best}\n(overfitting starts after this)",
                xy=(best, history["val_loss"][best - 1]),
                xytext=(best + 2, max(history["val_loss"]) * 0.98),
                arrowprops={"arrowstyle": "->", "color": "#555"}, fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss (with pos_weight)")
    ax.set_title("Training vs validation loss")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, path=CONFUSION_PATH) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred,
                                            display_labels=["not high", "high (>= 8)"],
                                            cmap="Reds", colorbar=False, ax=ax)
    ax.set_title("Test set confusion matrix (MLP)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(track: bool = False) -> None:
    params = load_best_params()
    print(f"Best Optuna trial {params['best_trial_number']}: validation F1 "
          f"{params['best_val_f1']:.3f}")
    print(f"  layers {params['hidden_sizes']}, dropout {params['dropout']:.2f}, "
          f"lr {params['lr']:.4f}, batch {params['batch_size']}, "
          f"weight decay {params['weight_decay']:.4f}\n")

    model, history, data = train_final(params)
    best = history["best_epoch"]
    print(f"Trained {history['epochs_run']} epochs. Lowest validation loss at epoch {best} "
          f"({history['val_loss'][best - 1]:.4f}); after that validation loss rises "
          f"while training loss keeps falling: overfitting.")
    print(f"Kept the weights from epoch {best}.\n")

    m = test_metrics(model, data)
    cm = m["confusion_matrix"]
    print(f"TEST SET (used once, {len(m['_y_true'])} titles, "
          f"{int(m['_y_true'].sum())} highly rated):")
    print(f"  F1 {m['f1']} | precision {m['precision']} | recall {m['recall']} "
          f"| accuracy {m['accuracy']}")
    print(f"  found {cm['true_positive']} of {cm['true_positive'] + cm['false_negative']} "
          f"highly rated titles; {cm['false_positive']} false alarms")
    print(f"\nCompared with Project 2 (Random Forest, same test set): "
          f"F1 {P2_TEST_F1} -> MLP F1 {m['f1']} ({m['f1'] - P2_TEST_F1:+.3f})")

    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    plot_loss_curves(history)
    plot_confusion(m["_y_true"], m["_y_pred"])
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    results = {
        "best_params": {k: params[k] for k in
                        ("lr", "hidden_sizes", "dropout", "batch_size", "weight_decay")},
        "best_val_f1_optuna": round(params["best_val_f1"], 3),
        "epochs_trained": history["epochs_run"],
        "best_epoch": best,
        "test": {k: v for k, v in m.items() if not k.startswith("_")},
        "project2_random_forest_test_f1": P2_TEST_F1,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved: reports/results.json, reports/loss_curves.png, "
          "reports/confusion_matrix.png, models/final_model.pt")

    if track:    # optional: record this final run in MLflow (see tracking.py)
        from src.tracking import log_final_run
        run_id = log_final_run(model, data, params, history, results)
        print(f"Logged final run to MLflow: {run_id}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Final model, test set once, loss curves")
    parser.add_argument("--track", action="store_true", help="also log the final run to MLflow")
    main(track=parser.parse_args().track)
