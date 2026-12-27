import numpy as np
import pandas as pd
import torch

from .data import OUTPUT, returns, splits
from .model import Model, features, prepare
from .run import CONFIGS


def check_attention():
    torch.manual_seed(17)
    x, _ = returns()
    raw = torch.tensor(x, dtype=torch.float32)
    model = Model(2)
    groups = {p: features(raw, p) for p in (5, 20)}
    _, train, test = next(splits())
    data = prepare(groups, train, 0, (5, 20), True)
    for layer, (z, valid), period in zip(model.groups, data, (5, 20), strict=True):
        values = groups[period][0]
        for day in (100, 249, 250, 753):
            idx = day - 100
            count = min(day, 250) // period
            assert valid[idx].sum() == count
            history = raw[day-count*period:day].flip(0).reshape(count, period, 50)
            torch.testing.assert_close(values[idx, :, :count, 0], history.mean(1).T)
            torch.testing.assert_close(values[idx, :, :count, 1], history.square().mean(1).sqrt().T)
        z, valid = z[::50], valid[::50]
        part, weights = layer(z, valid)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        assert torch.all(weights.masked_select(~valid[:, None, 1:]) == 0)
        past = z[:, :, 1:]
        scores = layer.query(z[:, :, :1]) @ layer.key(past).transpose(-2, -1) / 8**0.5
        expected = scores.masked_fill(~valid[:, None, None, 1:], -torch.inf).softmax(-1)
        torch.testing.assert_close(weights, expected.squeeze(-2))
        torch.testing.assert_close(part[..., 3:], (expected @ layer.value(past)).squeeze(-2))
        assert (weights[-1, 0] - weights[-1, 1]).abs().max() > 1e-6
    restricted = {p: features(raw[:, train], p) for p in (5, 20)}
    train_data = prepare(restricted, np.arange(40), 0, (5, 20), True)
    for p, (z, valid), (train_z, _) in zip((5, 20), data, train_data, strict=True):
        torch.testing.assert_close(train_z, z[:, train])
        torch.testing.assert_close(features(raw[:251], p)[0][-1], groups[p][0][150])
    for _, train, test in splits():
        assert not set(train) & set(test)
        assert len(set(train) | set(test)) == 50
    print("可训练参数", sum(p.numel() for p in model.parameters()))


def evaluate():
    daily = pd.read_csv(OUTPUT / "daily.csv", header=[0, 1], index_col=0)
    v1 = pd.read_csv(OUTPUT / "v1_daily.csv", index_col=0)
    log = pd.read_csv(OUTPUT / "runs.csv")
    np.testing.assert_array_equal(daily.index, np.arange(250, 754))
    np.testing.assert_array_equal(v1.index, daily.index)
    assert daily.shape == (504, 35) and v1.shape == (504, 5)
    assert len(log) == 70 and np.isfinite(daily.values).all() and np.isfinite(v1.values).all()
    for name in CONFIGS:
        actual = log[log.model == name].groupby("fold").test_score.mean()
        np.testing.assert_allclose(daily[name].mean(), actual, atol=1e-10)
    means = daily.T.groupby(level=0).mean().T
    means["V1"] = v1.mean(axis=1)
    # 各组共用同一组连续日期，保留同期股票间的相关性。
    rng = np.random.default_rng(202604)
    starts = rng.integers(0, 504, (5000, 26))
    days = ((starts[:, :, None] + np.arange(20)) % 504).reshape(5000, -1)[:, :504]
    rows = []
    for name in means:
        gap = (means[name] - means.attention).to_numpy()
        low, high = np.quantile(gap[days].mean(axis=1), [0.025, 0.975])
        rows.append(dict(model=name, score=means[name].mean(), delta=gap.mean(), low=low, high=high))
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(3)
    check_attention()
    evaluate()
