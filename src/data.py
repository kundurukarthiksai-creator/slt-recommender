"""Read MovieLens 100K and create reproducible, user-stratified splits."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def load_ratings(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-based user/item indices and ratings from u.data or its ZIP."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            raw = archive.read("ml-100k/u.data")
    else:
        raw = path.read_bytes()
    data = np.loadtxt(BytesIO(raw), dtype=np.int64)
    if data.ndim != 2 or data.shape[1] < 3 or len(data) == 0:
        raise ValueError("Expected nonempty MovieLens rows: user, item, rating, timestamp.")
    if np.any(data[:, :2] < 1) or np.any((data[:, 2] < 1) | (data[:, 2] > 5)):
        raise ValueError("User/item identifiers must be positive and ratings in [1, 5].")
    return data[:, 0] - 1, data[:, 1] - 1, data[:, 2].astype(float)


def split_by_user(users: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reserve 20% per user for test, then 1/8 of development for validation.

    For users with at least three ratings, both held-out sets have at least
    one record. Returns row indices in train, validation, test order.
    """
    rng = np.random.default_rng(seed)
    train, valid, test = [], [], []
    for user in np.unique(users):
        rows = rng.permutation(np.flatnonzero(users == user))
        if len(rows) < 3:
            raise ValueError("Every user must have at least three observed ratings.")
        n_test = max(1, int(np.floor(0.2 * len(rows))))
        dev = rows[n_test:]
        n_valid = max(1, int(np.floor(len(dev) / 8)))
        test.extend(rows[:n_test]); valid.extend(dev[:n_valid]); train.extend(dev[n_valid:])
    splits = tuple(np.asarray(v, dtype=np.int64) for v in (train, valid, test))
    assert np.array_equal(np.sort(np.concatenate(splits)), np.arange(len(users)))
    return splits
