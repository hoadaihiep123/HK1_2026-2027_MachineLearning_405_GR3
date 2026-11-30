"""Shared paths and constants. Anchored on the repo root, never hardcoded."""
from pathlib import Path

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
REPORTS_DIR = ROOT / "reports"

LOG_FILE = LOGS_DIR / "runs.jsonl"

CUSTOMER_RAW = RAW_DIR / "Mall_Customers.csv"
IMAGE_RAW = RAW_DIR / "segmentation_image.jpg"
CUSTOMERS_CLEAN = PROCESSED_DIR / "customers_clean.csv"
CUSTOMERS_SCALED = PROCESSED_DIR / "customers_scaled.csv"
CUSTOMERS_SCALED_GENDER = PROCESSED_DIR / "customers_scaled_with_gender.csv"

MAIN_FEATURES = ["age", "annual_income", "spending_score"]
K_RANGE = range(2, 11)
IMAGE_MAX_SIDE = 400
