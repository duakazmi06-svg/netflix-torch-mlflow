"""Tests for the data and model stage."""
import torch

from src.config import ALL_FEATURES, SEED
from src.data import TitlesDataset, load_splits, make_loaders
from src.model import RatingMLP, make_loss, predict_proba


def test_three_way_split_is_stratified_and_disjoint():
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits()
    assert (len(X_tr), len(X_va), len(X_te)) == (1089, 273, 341)
    assert not set(X_tr.index) & set(X_va.index)
    for y in (y_va, y_te):
        assert abs(y.mean() - y_tr.mean()) < 0.01
    assert list(X_tr.columns) == ALL_FEATURES


def test_preprocessor_is_fitted_on_train_only():
    X_tr, X_va, *_ = load_splits()
    b = make_loaders(save_preprocessor=False)
    scaler = b.preprocessor.named_transformers_["num"].named_steps["scale"]
    train_year_mean = X_tr["release_year"].mean()
    assert abs(scaler.mean_[1] - train_year_mean) < 1e-9          # learned from train
    assert abs(scaler.mean_[1] - X_va["release_year"].mean()) > 1e-6


def test_dataset_items_are_tensors():
    ds = TitlesDataset([[1.0, 2.0], [3.0, 4.0]], [0, 1])
    x, y = ds[1]
    assert len(ds) == 2 and x.shape == (2,) and y.shape == (1,)
    assert x.dtype == torch.float32 and y.item() == 1.0


def test_batch_shapes_through_model():
    b = make_loaders(save_preprocessor=False)
    X, y = next(iter(b.train_loader))
    assert X.shape == (64, b.n_features) and y.shape == (64, 1)
    out = RatingMLP(b.n_features)(X)
    assert out.shape == (64, 1)
    assert make_loss(b.pos_weight)(out, y).ndim == 0               # one number


def test_shuffle_is_reproducible():
    first = next(iter(make_loaders(save_preprocessor=False).train_loader))[0]
    again = next(iter(make_loaders(save_preprocessor=False).train_loader))[0]
    assert torch.equal(first, again)


def test_pos_weight_matches_imbalance():
    b = make_loaders(save_preprocessor=False)
    assert 3.5 < b.pos_weight < 4.0                               # ~861 / 228


def test_dropout_off_in_eval_mode():
    torch.manual_seed(SEED)
    m = RatingMLP(10, dropout=0.5)
    x = torch.randn(4, 10)
    p1, p2 = predict_proba(m, x), predict_proba(m, x)
    assert torch.equal(p1, p2) and ((p1 >= 0) & (p1 <= 1)).all()
