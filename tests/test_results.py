"""Tests for the results stage (short training so the test stays fast)."""
from src import results as r


def test_best_params_file_has_what_results_needs():
    p = r.load_best_params()
    for key in ("lr", "hidden_sizes", "dropout", "batch_size", "weight_decay"):
        assert key in p


def test_train_final_keeps_best_epoch(tmp_path):
    model, history, data = r.train_final(r.load_best_params(), epochs=4)
    assert history["epochs_run"] == 4                       # no early stop
    best = history["best_epoch"]
    assert 1 <= best <= 4
    assert history["val_loss"][best - 1] == min(history["val_loss"])
    r.plot_loss_curves(history, path=tmp_path / "loss.png")
    assert (tmp_path / "loss.png").stat().st_size > 0


def test_test_metrics_are_consistent():
    model, _, data = r.train_final(r.load_best_params(), epochs=2)
    m = r.test_metrics(model, data)
    cm = m["confusion_matrix"]
    assert sum(cm.values()) == 341                          # every test title counted once
    assert cm["true_positive"] + cm["false_negative"] == 71
    assert 0 <= m["f1"] <= 1
