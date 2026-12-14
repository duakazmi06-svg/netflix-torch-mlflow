"""Viva demo: trace ONE batch through the model and print the tensor shape
after every layer.

    python -m src.shapes
"""
import torch

from src.data import make_loaders, set_seed
from src.model import RatingMLP, make_loss


def main() -> None:
    set_seed()
    b = make_loaders(save_preprocessor=False)
    model = RatingMLP(b.n_features)
    model.eval()                                    # Dropout off for a clean trace

    X, y = next(iter(b.train_loader))               # one batch from the DataLoader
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
    main()
