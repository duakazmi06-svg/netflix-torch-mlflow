"""Tuning stage: Optuna searches for the best hyperparameters.

A hyperparameter is a setting WE choose before training (learning rate, layer
sizes, dropout, batch size, weight decay). The weights are learned by training;
hyperparameters are not, so we search for good ones.

How one trial works:
  1. Optuna suggests a set of hyperparameters (the "search space" below).
  2. We build a fresh RatingMLP with those values and train it on the TRAIN set.
  3. After every epoch we measure F1 on the VALIDATION set (never on test).
  4. We report that score to Optuna. If the trial is clearly worse than the
     others at the same epoch, Optuna PRUNES it (stops it early to save time).
  5. The trial's score is its validation F1; Optuna tries to MAXIMISE it.

The test set is not used here. It is touched once, in results.py.

Run:  python -m src.tune                (30 trials)
      python -m src.tune --trials 5     (quick check)
"""
from __future__ import annotations

import argparse
import copy
import json

import optuna
import torch
from sklearn.metrics import f1_score

from src.config import REPORTS_DIR, SEED
from src.data import make_loaders, set_seed
from src.model import RatingMLP, make_loss
from src.train import evaluate, train_one_epoch

N_TRIALS = 30          # how many hyperparameter sets to try
MAX_EPOCHS = 50        # upper limit per trial (early stopping usually ends sooner)
PATIENCE = 5           # stop a trial if validation loss does not improve for 5 epochs
BEST_PARAMS_PATH = REPORTS_DIR / "best_params.json"
TRIALS_TABLE_PATH = REPORTS_DIR / "optuna_trials.csv"


# ---------------------------------------------------------------- search space
def suggest_params(trial: optuna.Trial) -> dict:
    """Ask Optuna for one value of each hyperparameter."""
    n_layers = trial.suggest_int("n_layers", 1, 3)
    hidden_sizes = tuple(
        trial.suggest_categorical(f"units_l{i}", [16, 32, 64, 128])
        for i in range(n_layers))
    return {
        # log=True: try 0.0001, 0.001, 0.01 equally often, not mostly big numbers
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "hidden_sizes": hidden_sizes,
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }


# ---------------------------------------------------------------- one trial
def build_objective(max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
                    device: str = "cpu"):
    """Return the function Optuna calls once per trial."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)

        data = make_loaders(batch_size=params["batch_size"], save_preprocessor=False)
        set_seed()                                   # same start for every trial
        model = RatingMLP(data.n_features, params["hidden_sizes"],
                          params["dropout"]).to(device)
        loss_fn = make_loss(data.pos_weight).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"],
                                     weight_decay=params["weight_decay"])

        history = {"train_loss": [], "val_loss": [], "val_f1": []}
        best_loss, best_state, bad_rounds = float("inf"), None, 0

        for epoch in range(max_epochs):
            train_loss = train_one_epoch(model, data.train_loader, loss_fn,
                                         optimizer, device)
            val_loss, y_true, y_prob = evaluate(model, data.val_loader, loss_fn, device)
            val_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_f1"].append(val_f1)

            trial.report(val_f1, step=epoch)         # tell Optuna how we are doing
            if trial.should_prune():                 # clearly worse than other trials
                raise optuna.TrialPruned()

            if val_loss < best_loss:                 # early stopping on validation loss
                best_loss, bad_rounds = val_loss, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_rounds += 1
                if bad_rounds >= patience:
                    break

        model.load_state_dict(best_state)            # score the BEST epoch's weights
        val_loss, y_true, y_prob = evaluate(model, data.val_loader, loss_fn, device)
        val_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)

        # Saved on the trial so tracking.py (MLflow) can log them per trial.
        trial.set_user_attr("history", history)
        trial.set_user_attr("epochs_run", len(history["train_loss"]))
        trial.set_user_attr("best_val_loss", float(val_loss))
        trial.set_user_attr("n_parameters", model.n_parameters())
        return float(val_f1)

    return objective


# ---------------------------------------------------------------- the study
def run_study(n_trials: int = N_TRIALS, max_epochs: int = MAX_EPOCHS,
              callbacks=None, save: bool = True) -> optuna.Study:
    """Run the search. `callbacks` are functions f(study, trial) called after
    every trial; tracking.py can pass one to create one MLflow run per trial."""
    study = optuna.create_study(
        direction="maximize",                                     # higher F1 is better
        sampler=optuna.samplers.TPESampler(seed=SEED),            # smart, reproducible
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        study_name="netflix-rating-mlp")
    study.optimize(build_objective(max_epochs), n_trials=n_trials,
                   callbacks=callbacks)
    if save:
        save_results(study)
    return study


def best_hyperparameters(study: optuna.Study) -> dict:
    """Best trial's values in the form RatingMLP / the optimiser need."""
    p = study.best_params
    n_layers = p["n_layers"]
    return {
        "lr": p["lr"],
        "hidden_sizes": [p[f"units_l{i}"] for i in range(n_layers)],
        "dropout": p["dropout"],
        "batch_size": p["batch_size"],
        "weight_decay": p["weight_decay"],
    }


def save_results(study: optuna.Study) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    best = best_hyperparameters(study)
    best["best_val_f1"] = study.best_value
    best["best_trial_number"] = study.best_trial.number
    BEST_PARAMS_PATH.write_text(json.dumps(best, indent=2), encoding="utf-8")
    df = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    df.to_csv(TRIALS_TABLE_PATH, index=False)


def summarise(study: optuna.Study) -> None:
    states = [t.state.name for t in study.trials]
    print(f"\nTrials: {len(states)}  | complete: {states.count('COMPLETE')}"
          f"  | pruned: {states.count('PRUNED')}")
    print(f"Best validation F1: {study.best_value:.3f} (trial {study.best_trial.number})")
    print("Best hyperparameters:")
    for k, v in best_hyperparameters(study).items():
        print(f"  {k:<13} {v}")
    print(f"\nSaved: {BEST_PARAMS_PATH.relative_to(BEST_PARAMS_PATH.parents[1])}, "
          f"{TRIALS_TABLE_PATH.relative_to(TRIALS_TABLE_PATH.parents[1])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # keep the console tidy
    summarise(run_study(n_trials=args.trials))
