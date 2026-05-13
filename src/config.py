from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "TRAIN2.xlsx"

LEARNING_RATE = 0.01
DEFAULT_EPOCHS = 5000
RECORD_EVERY = 25

FEATURE_COLUMN = "midterm"
TARGET_COLUMN = "final"
SCORE_MIN = 0.0
SCORE_MAX = 10.0
