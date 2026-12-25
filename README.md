# Netflix Content Intelligence: PyTorch + Optuna + MLflow (Project 3)

**Programming for AI, Project 3.** Train and tune a PyTorch model with Optuna, and track every experiment, parameter, metric and the final model with MLflow.

Third part of one project:
1. [ETL + EDA](https://github.com/duakazmi06-svg/netflix-content-intelligence): 1,809 Netflix titles from the TMDB API
2. [scikit-learn pipeline](https://github.com/duakazmi06-svg/netflix-ml-pipeline): Random Forest, **test F1 0.614**
3. **This repo:** the same problem with a neural network

## The problem

Predict whether a Netflix title is **highly rated** (`vote_average >= 8`) from its metadata. Binary classification, imbalanced (20.9% high). We reuse Project 2's exact train/test split so the two approaches can be compared fairly.

| Set | Rows | Highly rated | Used for |
|---|---|---|---|
| train | 1,089 | 228 | learning the weights |
| validation | 273 | 57 | comparing epochs and Optuna trials (early stopping) |
| test | 341 | 71 | **once**, for the final score |

Preprocessing (median impute + scale numbers, one-hot categories, genre flags as they are) is fitted on **train only**, giving **49 input features**.

## The model

```
input   [batch, 49]
Linear  [batch, 64]  -> ReLU -> Dropout
Linear  [batch, 32]  -> ReLU -> Dropout
Linear  [batch, 1]   one logit per title  (5,313 trainable parameters at default sizes)
```

**Loss:** `BCEWithLogitsLoss(pos_weight=3.78)`, binary cross-entropy that applies the sigmoid itself. `pos_weight` = negatives / positives in train, so missing a highly rated title costs about 3.8x more.

## Team

| Member | Owns | Rubric mark |
|---|---|---|
| Dua Raza Kazmi | `config.py`, `data.py`, `model.py`, `shapes.py`, `results.py`, README | Data and model · Results |
| Ibtihaal | `train.py`: training loop, early stopping, loss curves | Training loop |
| Khadija Anwar | `tune.py`: Optuna search | Hyperparameter tuning |
| Amna Waseem | `tracking.py`, `load_model.py`: MLflow logging, UI, loading the model | MLflow tracking |

Shared settings (seed 42, paths, features, defaults) live in **`src/config.py`**.

## Setup

```bash
git clone https://github.com/duakazmi06-svg/netflix-torch-mlflow.git
cd netflix-torch-mlflow
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python -m src.data         # splits, preprocessing, DataLoaders (prints sizes)
python -m src.shapes       # trace one batch through the model, layer by layer
python -m pytest -q        # tests
```

```bash
python -m src.tune         # Optuna search (30 trials) -> reports/best_params.json
python -m src.results      # final model with the best params, test set once, loss curves
```
## Tracking with MLflow

The MLflow store (`mlflow.db`, `mlartifacts/`) stays on each laptop and is not committed, so create the runs once after cloning:

```bash
python -m src.tracking --trials 30   # Optuna search, one MLflow run per trial (~30 s)
python -m src.results --track        # final model + test set once, logged as run "final_model"
python -m src.tracking --ui          # MLflow UI at http://127.0.0.1:5000
python -m src.load_model             # load the logged model from MLflow and predict one title
```
## Results

| | Value |
|---|---|
| Best Optuna trial | #6 · validation F1 **0.662** |
| Best hyperparameters | layers [32, 128] · dropout 0.44 · lr 0.0019 · batch 128 · weight decay 0.0011 |
| Overfitting | validation loss is lowest at **epoch 8**, then rises while training loss keeps falling; the epoch-8 weights are kept (`reports/loss_curves.png`) |
| **Test F1 (used once)** | **0.596** · precision 0.479 · recall 0.789 · accuracy 0.777 |
| Confusion matrix | found 56 of 71 highly rated titles · 61 false alarms |
| vs Project 2 Random Forest | test F1 0.614, so the MLP is slightly lower (-0.018) |

On 1,362 rows of tabular data, a tree ensemble is usually as good as or better than a neural network; the MLP trades precision for recall (it finds more highly rated titles but raises more false alarms).

## Structure

```
netflix-torch-mlflow/
├── data/
│   ├── train.csv          # Project 2's training split
│   └── test.csv           # Project 2's test split
├── src/
│   ├── config.py          # shared settings
│   ├── data.py            # splits, preprocessing, Dataset, DataLoaders
│   ├── model.py           # RatingMLP (nn.Module) + loss
│   ├── shapes.py          # tensor-shape trace for one batch
│   ├── train.py           # training loop, early stopping
│   ├── tune.py            # Optuna search
│   └── results.py         # final model, test set once, loss curves
├── models/                # preprocessor.joblib (created by src.data)
├── reports/               # loss curves, results
├── tests/
└── requirements.txt
```
