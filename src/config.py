"""Shared settings for Project 3. Everyone imports from here.

Same problem as Project 2 (predict if a Netflix title is highly rated,
vote_average >= 8) and the SAME train/test split, so the neural network can be
compared directly with Project 2's Random Forest.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"   # Project 2's training split
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"     # Project 2's test split
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42                 # torch, numpy, the validation split and the DataLoader shuffle
VAL_SIZE = 0.20           # 20% of TRAIN becomes the validation set (for Optuna / early stopping)
BATCH_SIZE = 64           # default; Optuna may tune it

TARGET = "is_high_rated"
NUMERIC_FEATURES = ["runtime", "release_year", "log_vote_count", "log_popularity"]
CATEGORICAL_FEATURES = ["media_type", "original_language", "main_country"]
GENRE_FEATURES = [
    "genre_action", "genre_action_adventure", "genre_adventure", "genre_animation",
    "genre_comedy", "genre_crime", "genre_documentary", "genre_drama", "genre_family",
    "genre_fantasy", "genre_history", "genre_horror", "genre_kids", "genre_music",
    "genre_mystery", "genre_reality", "genre_romance", "genre_science_fiction",
    "genre_sci_fi_fantasy", "genre_thriller", "genre_war_politics",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + GENRE_FEATURES

# Project 2's final Random Forest on the same test set (reports/test_results.json there)
P2_TEST_F1 = 0.614

# Model defaults (Optuna tunes these)
HIDDEN_SIZES = (64, 32)
DROPOUT = 0.2
