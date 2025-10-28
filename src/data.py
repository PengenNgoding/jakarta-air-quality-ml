from __future__ import annotations
import numpy as np

def load_dummy(n=200, d=4, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X @ np.arange(1, d+1)).astype(float) + rng.normal(scale=0.3, size=n)
    return X, y
