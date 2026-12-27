import argparse

import numpy as np
import pandas as pd

from benchmark.model import StiefelFactorModel, check_stiefel
from .cross_section_experiment import DEST
from .data import OUTPUT, returns, splits


def daily_score(prediction, target):
    def unit_rows(values):
        lengths = np.sqrt(np.einsum("ij,ij->i", values, values))
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("Invalid daily cross section")
        return values / lengths[:, None]

    return np.einsum("ij,ij->i", unit_rows(prediction), unit_rows(target)).mean()


def verify(include_corr_vol=False):
    raw, target = returns()
    np.testing.assert_equal(target.shape, (504, 50))
    # 直接从逐日切片构造历史，独立验证窗口次序与导出参数。
    history = np.stack([raw[t - 250:t][::-1].T for t in range(250, 754)])
    folds = pd.read_csv(DEST / "folds.csv", index_col="fold")
    pooled = pd.read_csv(DEST / "pooled_oof.csv", index_col=0)["pooled_oof_cosine"]
    np.testing.assert_array_equal(folds.index, np.arange(5))
    expected = {"V1": 0.039683, "equal": 0.065849, "cross_section": 0.066243}
    if include_corr_vol:
        expected["corr_vol"] = 0.059923
    scores = {}
    for name, reported in expected.items():
        folder = OUTPUT / name if name in {"V1", "corr_vol"} else DEST / name
        prediction = np.full_like(target, np.nan)
        for fold, _, test in splits():
            model = StiefelFactorModel.load(folder / f"fold_{fold}.csv")
            # 所有股票使用单位长度的预测方向，消除各训练组整体尺度的差异。
            prediction[:, test] = history[:, test] @ model.A @ model.beta / np.linalg.norm(model.beta)
            if name != "corr_vol":
                score = daily_score(prediction[:, test], target[:, test])
                np.testing.assert_allclose(score, folds.loc[fold, name], rtol=0, atol=1e-12)
        scores[name] = daily_score(prediction, target)
        if name != "corr_vol":
            np.testing.assert_allclose(scores[name], pooled.loc[name], rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores[name], reported, rtol=0, atol=5e-7)
        print(f"{name} pooled cosine {scores[name]:.9f}")
    np.testing.assert_array_less(folds.equal.to_numpy(), folds.cross_section.to_numpy())
    gain = scores["cross_section"] - scores["equal"]
    np.testing.assert_allclose(gain, 0.000394, rtol=0, atol=5e-7)
    model = StiefelFactorModel.load(DEST / "submission.csv")
    training = daily_score(history @ model.A @ model.beta, target)
    np.testing.assert_allclose(training, 0.093199, rtol=0, atol=5e-7)
    print(f"Attention gain {gain:.9f}, training cosine {training:.9f}")
    print(f"Max Stiefel error {check_stiefel(model.A):.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-corr-vol", action="store_true")
    verify(parser.parse_args().include_corr_vol)
