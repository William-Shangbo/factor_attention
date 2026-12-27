from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


D, F = 250, 10


def cosine(pred, target):
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError("Predictions and targets must have matching date and stock axes")
    denominator = np.linalg.norm(pred, axis=1) * np.linalg.norm(target, axis=1)
    if not np.all(np.isfinite(denominator) & (denominator > 0)):
        raise ValueError("Daily cosine requires finite nonzero cross sections")
    return (pred * target).sum(axis=1) / denominator


def check_stiefel(A):
    if A.shape != (D, F):
        raise ValueError(f"Expected a {D} by {F} loading matrix")
    error = np.max(np.abs(A.T @ A - np.eye(F)))
    if not error <= 1e-6:
        raise ValueError(f"Stiefel orthogonality error {error}")
    return float(error)


@dataclass(frozen=True)
class StiefelFactorModel:
    A: np.ndarray
    beta: np.ndarray

    def __post_init__(self):
        check_stiefel(self.A)
        if self.beta.shape != (F,) or not np.all(np.isfinite(self.beta)):
            raise ValueError("Expected ten finite factor coefficients")
        if np.linalg.norm(self.beta) == 0:
            raise ValueError("Factor coefficients must define a nonzero direction")
        for field in ("A", "beta"):
            values = getattr(self, field).copy()
            values.setflags(write=False)
            object.__setattr__(self, field, values)

    @property
    def direction(self):
        return self.A @ self.beta

    def predict(self, history):
        return history @ self.direction

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(np.r_[self.A.ravel(), self.beta]).to_csv(path)
        saved = self.load(path)
        np.testing.assert_array_equal(saved.A, self.A)
        np.testing.assert_array_equal(saved.beta, self.beta)
        return check_stiefel(saved.A)

    @classmethod
    def load(cls, path: Path):
        frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
        size = D * F + F
        if frame.shape != (size, 1) or not np.array_equal(frame.index, np.arange(size)):
            raise ValueError("Expected 2,510 ordered submission parameters")
        values = frame.to_numpy(dtype=float).ravel()
        return cls(values[:D * F].reshape(D, F), values[D * F:])
