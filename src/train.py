"""Training stage: the training loop, evaluation and early stopping.

Function names are shared with Khadija (tune.py) and Amna (tracking).
Keep them as they are.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score


def train_one_epoch(model, loader, loss_fn, optimizer, device="cpu") -> float:
    """One pass over the training data. Returns the average training loss."""
    model.train()                       # Dropout ON while learning
    total, count = 0.0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()           # 1. clear old gradients
        logits = model(X)               # 2. forward pass
        loss = loss_fn(logits, y)       # 3. how wrong were we?
        loss.backward()                 # 4. work out how to fix each weight
        optimizer.step()                # 5. nudge the weights
        total += loss.item() * len(X)
        count += len(X)
    return total / count


def evaluate(model, loader, loss_fn, device="cpu"):
    """Measure without learning. Returns (average loss, true labels, predicted probabilities)."""
    model.eval()                        # Dropout OFF
    total, count = 0.0, 0
    labels, probs = [], []
    with torch.no_grad():               # no gradients, no weight changes
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            total += loss_fn(logits, y).item() * len(X)
            count += len(X)
            labels.append(y.cpu().numpy().ravel())
            probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
    return total / count, np.concatenate(labels), np.concatenate(probs)


def fit(model, train_loader, val_loader, optimizer, loss_fn,
        epochs=50, patience=5, device="cpu") -> dict:
    """Train for up to `epochs` rounds. Stop early if validation loss has not
    improved for `patience` rounds. Keep the weights from the best round."""
    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_loss, best_state, bad_rounds = float("inf"), None, 0

    for _ in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, y_true, y_prob = evaluate(model, val_loader, loss_fn, device)
        val_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        if val_loss < best_loss:
            best_loss, bad_rounds = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_rounds += 1
            if bad_rounds >= patience:
                break                   # validation stopped improving: stop early

    if best_state is not None:
        model.load_state_dict(best_state)   # return the best weights, not the last ones
    history["best_val_loss"] = best_loss
    history["epochs_run"] = len(history["train_loss"])
    return history