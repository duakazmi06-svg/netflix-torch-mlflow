"""Data stage: splits, preprocessing, Dataset and DataLoaders.

Three sets, each with one job:
  train       (~1,089 rows)  the model learns its weights from these
  validation  (~273 rows)    used to compare epochs / Optuna trials; never trained on
  test        (341 rows)     touched ONCE at the very end for the final score

train + validation together are Project 2's training split; test is Project 2's
test split, unchanged. The preprocessing (impute, scale, one-hot) is FITTED on
the train set only and then applied to validation and test, so nothing about
those sets leaks into the model.

A Dataset turns one row into a (features, label) pair of tensors; a DataLoader
groups rows into shuffled batches of BATCH_SIZE for training.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.config import (BATCH_SIZE, CATEGORICAL_FEATURES, GENRE_FEATURES,
                        NUMERIC_FEATURES, PREPROCESSOR_PATH, SEED, TARGET,
                        TEST_PATH, TRAIN_PATH, VAL_SIZE)


def set_seed(seed: int = SEED) -> None:
    """Same seed everywhere, so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- splits
def load_splits():
    """Return (X_train, X_val, X_test, y_train, y_val, y_test) as DataFrames/Series."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    X_full, y_full = train.drop(columns=TARGET), train[TARGET]
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=VAL_SIZE, stratify=y_full, random_state=SEED)
    return (X_train, X_val, test.drop(columns=TARGET),
            y_train, y_val, test[TARGET])


# ---------------------------------------------------------------- preprocessing
def build_preprocessor() -> ColumnTransformer:
    """Numbers -> median impute + scale; categories -> one-hot; genres as they are.
    Neural networks need scaled inputs: big raw values (e.g. release_year ~2020)
    would dominate the weights and make training unstable."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=10,
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES),
                              ("genre", "passthrough", GENRE_FEATURES)],
                             verbose_feature_names_out=False)


# ---------------------------------------------------------------- Dataset
class TitlesDataset(Dataset):
    """One item = (features as a float32 tensor of shape [n_features],
                   label as a float32 tensor of shape [1])."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    n_features: int
    pos_weight: float        # (# negatives / # positives) in train, for the loss
    feature_names: list
    preprocessor: ColumnTransformer


def make_loaders(batch_size: int = BATCH_SIZE, save_preprocessor: bool = True) -> DataBundle:
    set_seed()
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    pre = build_preprocessor()
    Xtr = pre.fit_transform(X_train)        # FIT on train only
    Xva = pre.transform(X_val)              # only apply to validation / test
    Xte = pre.transform(X_test)
    if save_preprocessor:
        PREPROCESSOR_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(pre, PREPROCESSOR_PATH)  # needed later to predict new titles

    g = torch.Generator().manual_seed(SEED)  # same shuffle order every run
    train_loader = DataLoader(TitlesDataset(Xtr, y_train), batch_size=batch_size,
                              shuffle=True, generator=g)
    # validation/test are not shuffled: order doesn't matter when we only measure
    val_loader = DataLoader(TitlesDataset(Xva, y_val), batch_size=256, shuffle=False)
    test_loader = DataLoader(TitlesDataset(Xte, y_test), batch_size=256, shuffle=False)

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    return DataBundle(train_loader, val_loader, test_loader, Xtr.shape[1], pos_weight,
                      list(pre.get_feature_names_out()), pre)


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    b = make_loaders()
    for name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"{name:<11} {len(y):>5} rows  | highly rated: {int(y.sum()):>3} ({y.mean():.1%})")
    print(f"\nFeatures after preprocessing: {b.n_features}")
    print(f"Batches per epoch: {len(b.train_loader)} (batch size {b.train_loader.batch_size})")
    print(f"pos_weight for the loss: {b.pos_weight:.2f}")
    print(f"Saved preprocessor: models/{PREPROCESSOR_PATH.name}")
