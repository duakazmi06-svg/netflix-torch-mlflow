"""Viva demo: trace ONE batch through the FINAL model (Optuna's best
hyperparameters) and print the tensor shape after every layer.

    python -m src.shapes             # final tuned model (reports/best_params.json)
    python -m src.shapes --default   # the default sizes from config.py instead
"""
import argparse
import json

import torch

from src.config import DROPOUT, HIDDEN_SIZES, REPORTS_DIR
from src.data import make_loaders, set_seed
from src.model import RatingMLP, make_loss

BEST_PARAMS_PATH = REPORTS_DIR / "best_params.json"


def model_settings(use_default: bool):
    """(hidden_sizes, dropout, batch_size, label) of the model to trace."""
    if not use_default and BEST_PARAMS_PATH.exists():
        p = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
        return (tuple(p["hidden_sizes"]), p["dropout"], p["batch_size"],
                f"final model (Optuna best trial {p['best_trial_number']})")
    return HIDDEN_SIZES, DROPOUT, 64, "default sizes from config.py"


def main(use_default: bool = False) -> None:
    hidden, dropout, batch_size, label = model_settings(use_default)
    set_seed()
    b = make_loaders(batch_size=batch_size, save_preprocessor=False)
    model = RatingMLP(b.n_features, hidden, dropout)
    model.eval()                                    # Dropout off for a clean trace

    X, y = next(iter(b.train_loader))               # one batch from the DataLoader
    print(f"Tracing the {label}: {[b.n_features, *hidden, 1]}")
    print(f"Batch from DataLoader: X {tuple(X.shape)}, y {tuple(y.shape)}\n")
    print(f"{'step':<4} {'layer':<52} output shape")
    print(f"{'':<4} {'input':<52} {tuple(X.shape)}")
    out = X
    with torch.no_grad():
        for i, layer in enumerate(model.net):
            out = layer(out)
            print(f"{i:<4} {str(layer):<52} {tuple(out.shape)}")
        prob = torch.sigmoid(out)
        loss = make_loss(b.pos_weight)(out, y)

    print(f"\nsigmoid(logits) -> probabilities {tuple(prob.shape)}, "
          f"e.g. {[round(p, 3) for p in prob[:3].squeeze(1).tolist()]}")
    print(f"BCEWithLogitsLoss(pos_weight={b.pos_weight:.2f}) on this batch: {loss.item():.4f}")
    print(f"Trainable parameters: {model.n_parameters():,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trace one batch through the model")
    parser.add_argument("--default", action="store_true",
                        help="trace the default sizes instead of the tuned model")
    main(parser.parse_args().default)
