import numpy as np
import pytest


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)

    def unit(x):
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    centers = unit(rng.normal(size=(5, 48)))
    gold = rng.integers(0, 5, 300)
    texts = unit(centers[gold] + 0.14 * rng.normal(size=(300, 48)))
    names = unit(centers + 0.22 * rng.normal(size=(5, 48)))
    return names, texts, gold
