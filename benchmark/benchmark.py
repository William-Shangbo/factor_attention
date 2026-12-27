from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from data_preprocessor import QRTCSVSource, QRTLagSampleBuilder

from .model import D, F, StiefelFactorModel, check_stiefel, cosine

ROOT = Path(__file__).resolve().parent
IDENTITY = np.eye(D)


def load_raw():
    return QRTCSVSource(ROOT / "data", lookback=D).load()


def make_samples(x, y):
    return QRTLagSampleBuilder(lookback=D).build(x, y)


def build_prior():
    factors = np.zeros((D, F))
    factors[:5, 0] = -1
    factors[5:21, 1] = np.exp(-np.linspace(0, 2, 16))
    factors[20:60, 2] = np.exp(-np.linspace(0, 3, 40))
    factors[60:120, 3] = np.exp(-np.linspace(0, 3, 60))
    factors[120:, 4] = -1
    for col, days in enumerate((5, 20, 60), start=5):
        factors[:days, col] = -1 / np.sqrt(days)
    factors[:20, 8] = -np.exp(-np.linspace(0, 2, 20))
    factors[:5, 9], factors[5:15, 9] = 1, -0.5

    # V1 的第 5 列与第 0 列共线，固定随机种子生成补充方向。
    factors[:, 5] = np.random.RandomState(42).randn(D)
    A = np.zeros_like(factors)
    for i in range(F):
        v = factors[:, i].copy()
        for j in range(i):
            v -= np.dot(v, A[:, j]) * A[:, j]
        A[:, i] = v / np.linalg.norm(v)
    return A


def initial_loadings(seed):
    if seed == 42:
        return build_prior()
    return np.linalg.qr(np.random.RandomState(seed).randn(D, F))[0]


def cayley_retraction(A, grad, tau):
    # 报告第 6 页。两个矩阵都是 G 的多项式，交换次序后可直接求解线性方程。
    G = grad @ A.T - A @ grad.T
    return np.linalg.solve(IDENTITY + tau / 2 * G, IDENTITY - tau / 2 * G) @ A


def fit_beta(z, y):
    return np.linalg.lstsq(z, y, rcond=None)[0]


def optimize(X, y, A, n_stocks, steps, tau=0.3):
    if steps <= 0 or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Expected a positive step count and step size")
    actual = y.reshape(-1, n_stocks)
    max_error = check_stiefel(A)
    z = X @ A
    beta = fit_beta(z, y)
    best_score = -np.inf
    for step in range(1, steps + 1):
        residual = z @ beta - y
        grad = X.T @ np.outer(residual, beta)
        norm = np.linalg.norm(grad)
        if norm > 1e-10:
            grad /= norm
        A = cayley_retraction(A, grad, tau)
        max_error = max(max_error, check_stiefel(A))
        z = X @ A
        beta = fit_beta(z, y)
        pred = (z @ beta).reshape(-1, n_stocks)
        score = cosine(pred, actual).mean()
        if score > best_score:
            best_score, best_A, best_beta, best_step = score, A, beta, step
    return best_score, best_A, best_beta, best_step, max_error


@dataclass(frozen=True)
class StiefelTrainer:
    seeds: tuple[int, ...] = (42, *range(2000, 2012))
    prior_steps: int = 1000
    random_steps: int = 300
    tau: float = 0.3

    def fit(self, X, y, n_stocks) -> tuple[StiefelFactorModel, pd.DataFrame]:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct starting seeds")
        if X.shape != (y.size, D) or y.ndim != 1 or n_stocks <= 0 or y.size % n_stocks:
            raise ValueError("Expected complete cross sections and 250 lags")
        runs = []
        best = -np.inf
        for seed in self.seeds:
            steps = self.prior_steps if seed == 42 else self.random_steps
            score, A, beta, step, error = optimize(
                X, y, initial_loadings(seed), n_stocks, steps, self.tau
            )
            runs.append(dict(seed=seed, steps=steps, best_step=step, score=score, max_error=error))
            if score > best:
                best = score
                model = StiefelFactorModel(A, beta)
        return model, pd.DataFrame(runs)


def train():
    x, targets = load_raw()
    X, y = make_samples(x, targets)
    model, runs = StiefelTrainer().fit(X, y, len(x))
    output = ROOT / "results"
    model.save(output / "submission.csv")
    runs.to_csv(output / "training.csv", index=False)
    print(runs.to_string(index=False))
    print(f"V1 {runs.score.max():.12f}")


if __name__ == "__main__":
    train()
