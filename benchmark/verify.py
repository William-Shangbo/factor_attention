from hashlib import sha256

import numpy as np
import pandas as pd

from .benchmark import ROOT, build_prior, cayley_retraction, fit_beta, load_raw, make_samples


def verify():
    x, y = load_raw()
    X, target = make_samples(x, y)
    windows = np.lib.stride_tricks.sliding_window_view(x.values[:, :-1], 250, axis=1)
    windows = windows[:, :, ::-1].copy()
    np.testing.assert_array_equal(X.reshape(504, 50, 250), windows.transpose(1, 0, 2))
    np.testing.assert_array_equal(target.reshape(504, 50), y.values.T)

    # 使用实际训练数据核对报告中的 Cayley 方程和更新方向。
    A = build_prior()
    z = X @ A
    beta = fit_beta(z, target)
    residual = z @ beta - target
    grad = X.T @ np.outer(residual, beta)
    grad /= np.linalg.norm(grad)
    G = grad @ A.T - A @ grad.T
    updated = cayley_retraction(A, grad, 0.3)
    np.testing.assert_allclose(G.T, -G, atol=1e-14)
    np.testing.assert_allclose(updated - A, -0.15 * G @ (A + updated), atol=1e-13)
    np.testing.assert_allclose(updated.T @ updated, np.eye(10), atol=1e-12, rtol=0)
    np.testing.assert_array_less(np.linalg.norm(X @ updated @ beta - target), np.linalg.norm(residual))

    ref = ROOT / "reference" / "submission.csv"
    if sha256(ref.read_bytes()).hexdigest() != "40333261236af2cca95b60ef850cccb921e9663fb79c1199ab7e1d719d990fc6":
        raise ValueError("V1 参考参数校验失败")
    expected = pd.read_csv(ref, index_col=0)
    actual = pd.read_csv(ROOT / "results" / "submission.csv", index_col=0)
    pd.testing.assert_frame_equal(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_equal(actual.shape, (2510, 1))
    params = actual.values.ravel()
    A, beta = params[:2500].reshape(250, 10), params[2500:]
    np.testing.assert_allclose(A.T @ A, np.eye(10), atol=1e-12, rtol=0)
    predictions = windows @ (A @ beta)
    daily = (predictions * y.values).sum(axis=0) / (
        np.linalg.norm(predictions, axis=0) * np.linalg.norm(y.values, axis=0)
    )
    runs = pd.read_csv(ROOT / "results" / "training.csv")
    np.testing.assert_array_equal(runs.seed, [42, *range(2000, 2012)])
    np.testing.assert_array_equal(runs.steps, [1000] + [300] * 12)
    np.testing.assert_array_less(runs.max_error.values, 1e-6)
    np.testing.assert_allclose(daily.mean(), 0.1333496524001571, atol=1e-12, rtol=0)
    np.testing.assert_allclose(daily.mean(), runs.score.max(), atol=1e-12, rtol=0)
    print(f"V1 得分 {daily.mean():.12f}，最大参数差 {abs(actual.values-expected.values).max():.3e}")
    print(f"共检查 {runs.steps.sum()} 次更新，最大正交误差 {runs.max_error.max():.3e}")


if __name__ == "__main__":
    verify()
