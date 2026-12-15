"""Tests for the tuning stage (kept tiny so they run in seconds)."""
import optuna

from src.tune import best_hyperparameters, run_study, suggest_params


def test_search_space_stays_inside_its_bounds():
    study = optuna.create_study()
    for _ in range(20):
        trial = study.ask()
        p = suggest_params(trial)
        assert 1e-4 <= p["lr"] <= 1e-2
        assert 0.0 <= p["dropout"] <= 0.5
        assert 1e-6 <= p["weight_decay"] <= 1e-2
        assert p["batch_size"] in (32, 64, 128)
        assert 1 <= len(p["hidden_sizes"]) <= 3


def test_small_study_runs_and_returns_usable_best_params():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = run_study(n_trials=3, max_epochs=3, save=False)
    assert len(study.trials) == 3
    assert 0.0 <= study.best_value <= 1.0
    best = best_hyperparameters(study)
    assert set(best) == {"lr", "hidden_sizes", "dropout", "batch_size", "weight_decay"}
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    assert "history" in done[0].user_attrs        # tracking.py can read this
