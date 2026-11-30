"""K-Means image segmentation implemented from scratch (4 steps from the exercise)."""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

from sklearn.metrics import silhouette_score

from .config import IMAGE_MAX_SIDE, RANDOM_STATE
from .data_loader import load_image


def load_and_resize(path, max_side: int = IMAGE_MAX_SIDE) -> np.ndarray:
    """RGB float32 image in [0, 1], longest side = `max_side`."""
    img = load_image(path, max_side=max_side)  # RGB uint8 (OpenCV BGR handled here)
    return img.astype(np.float32) / 255.0


def kmeans_from_scratch(
    pixels: np.ndarray,
    k: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """The 4 steps of the exercise on a (N, 3) float array.

    1. init K centroids from random distinct pixels
    2. assign each pixel to the nearest centroid (euclidean)
    3. update centroid = mean of assigned pixels (empty cluster keeps old centroid)
    4. repeat until centroid shift < tol or max_iter

    Returns (centroids (k,3), labels (N,), inertia_history).
    """
    pixels = np.asarray(pixels, dtype=np.float32)
    n = pixels.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")
    rng = np.random.default_rng(random_state)
    centroids = pixels[rng.choice(n, size=k, replace=False)].copy()
    inertia_history: list[float] = []

    for _ in range(max_iter):
        d2 = ((pixels[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)  # (N, k)
        labels = d2.argmin(axis=1)
        inertia_history.append(float(d2[np.arange(n), labels].sum()))

        new_centroids = centroids.copy()
        for j in range(k):
            members = pixels[labels == j]
            if len(members):
                new_centroids[j] = members.mean(axis=0)
        shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        if shift < tol:
            break

    d2 = ((pixels[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    inertia_history.append(float(d2[np.arange(n), labels].sum()))
    return centroids, labels, inertia_history


def segment_image(image: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Replace every pixel by its centroid and reshape to the image shape."""
    h, w, c = image.shape
    return centroids[labels].reshape(h, w, c)


def evaluate_image(
    pixels: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
    sample_size: int = 5000,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Sampled silhouette (+ inertia when centroids are given) for a flat pixel array."""
    pixels = np.asarray(pixels, dtype=np.float32)
    labels = np.asarray(labels)
    out: dict[str, float] = {"inertia": np.nan}
    n = len(pixels)
    if sample_size and n > sample_size:
        idx = np.random.default_rng(random_state).choice(n, size=sample_size, replace=False)
        px, lb = pixels[idx], labels[idx]
    else:
        px, lb = pixels, labels
    out["silhouette"] = float(silhouette_score(px, lb)) if len(set(lb)) >= 2 else np.nan
    if centroids is not None:
        out["inertia"] = float(((pixels - centroids[labels]) ** 2).sum())
    return out


def save_image(path, image: np.ndarray) -> None:
    """Save an RGB float [0,1] or uint8 array via OpenCV (converts RGB->BGR)."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"Cannot encode image for {path}")
    buf.tofile(str(path))  # tofile (not imwrite) handles non-ASCII paths


if __name__ == "__main__":
    six = np.array(
        [
            [0.9, 0.1, 0.1], [0.8, 0.2, 0.1],  # red-ish
            [0.1, 0.9, 0.1], [0.1, 0.8, 0.2],  # green-ish
            [0.1, 0.1, 0.9], [0.2, 0.1, 0.8],  # blue-ish
        ],
        dtype=np.float32,
    )
    cents, labels, hist = kmeans_from_scratch(six, k=3)
    assert len(labels) == 6 and len(set(labels)) == 3
    assert all(hist[i] >= hist[i + 1] - 1e-4 * (1 + abs(hist[i])) for i in range(len(hist) - 1))
    img = six.reshape(3, 2, 3)
    seg = segment_image(img, labels, cents)
    assert seg.shape == img.shape
    ev = evaluate_image(six, labels, centroids=cents)
    assert ev["silhouette"] > 0.5 and np.isfinite(ev["inertia"])
    print("image_segmentation self-check OK")
