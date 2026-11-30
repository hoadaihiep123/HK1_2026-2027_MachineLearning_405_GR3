"""Shared paths and constants, anchored on the project root."""
from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.2
EPOCHS = 100
BATCH_SIZE = 32
HIDDEN_UNITS = (32, 16)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
REPORTS_DIR = ROOT / "reports"

BOSTON_RAW = RAW_DIR / "boston_housing.csv"
LOG_FILE = LOGS_DIR / "runs.jsonl"
HISTORY_FILE = LOGS_DIR / "mlp_training_history.csv"

TARGET = "MEDV"
