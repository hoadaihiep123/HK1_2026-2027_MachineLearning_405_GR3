"""Load raw customer data and images with canonical column names."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import CUSTOMER_RAW, IMAGE_MAX_SIDE, IMAGE_RAW

# Kaggle's file uses "Gender"; some mirrors use "Genre". Both map to `gender`.
COLUMN_MAP = {
    "CustomerID": "customer_id",
    "Gender": "gender",
    "Genre": "gender",
    "Age": "age",
    "Annual Income (k$)": "annual_income",
    "Spending Score (1-100)": "spending_score",
}
COLUMNS = ["customer_id", "gender", "age", "annual_income", "spending_score"]


def load_customers(path: Path = CUSTOMER_RAW) -> pd.DataFrame:
    """Read the raw CSV and return the canonical 5-column frame."""
    df = pd.read_csv(path).rename(columns=COLUMN_MAP)
    df = df.loc[:, ~df.columns.duplicated()]
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    df["gender"] = df["gender"].astype("category")
    return df[COLUMNS]


def load_image(path: Path = IMAGE_RAW, max_side: int = IMAGE_MAX_SIDE) -> np.ndarray:
    """Read an image as RGB uint8, downscaled so the longest side is `max_side`."""
    # cv2.imread cannot open paths with non-ASCII chars (the repo path has Vietnamese);
    # read the bytes ourselves and decode instead.
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        rgb = cv2.resize(
            rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    return rgb


if __name__ == "__main__":
    customers = load_customers()
    assert customers.shape == (200, 5)
    assert customers["customer_id"].is_unique
    assert customers.isna().sum().sum() == 0
    print(customers.dtypes.to_string())
    if IMAGE_RAW.exists():
        img = load_image()
        assert img.ndim == 3 and img.shape[2] == 3 and max(img.shape[:2]) <= IMAGE_MAX_SIDE
        print("image:", img.shape)
    print("data_loader self-check OK")
