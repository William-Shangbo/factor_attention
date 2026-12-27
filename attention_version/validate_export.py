import numpy as np
import pandas as pd
import torch

from benchmark.benchmark import check_stiefel, make_samples, load_raw
from .data import OUTPUT, cosine, returns, splits
from .experiment import DEST, mix
from .export import anchor, load_params
from .learn import fit_direction, learn_task, task_score, training_data
from .tokens import attention, states, tokens, windows


def check_tokens(raw):
    x = windows(raw)
    peers = (x.sum(axis=1, keepdims=True) - x) / (x.shape[1] - 1)
    for period in (5, 20):
        corr, vol = tokens(x, peers, period)
        for i, j in ((0, 0), (77, 1), (503, 250 // period - 1)):
            end = 250 + i - j * period
            segment = raw[end-period:end]
            rho = np.corrcoef(segment[:, 0], segment[:, 1:].mean(1))[0, 1]
            np.testing.assert_allclose(corr[i, 0, j], rho, atol=1e-12)
            np.testing.assert_allclose(vol[i, 0, j], segment[:, 0].std(ddof=1))
    features = states(x, peers)
    for period in (5, 20):
        alpha = attention(features[period], np.ones(4))
        np.testing.assert_allclose(alpha.sum(-1), 1)
        assert np.all(alpha > 0) and np.std(alpha[0, 0]) > 0
    np.testing.assert_array_equal(windows(raw[:251])[0], x[0])


def check_inner(raw, theta):
    train, val = np.arange(30), np.arange(30, 40)
    score = task_score(learn_task(raw, train, val), torch.tensor(theta, dtype=torch.float32))
    w = fit_direction(training_data(raw[:, train]), theta)
    pred = windows(raw[:, val]) @ w
    np.testing.assert_allclose(score.item(), cosine(pred, raw[250:, val]).mean(), atol=1e-6)


def calculate_intervals(daily):
    first = pd.read_csv(OUTPUT / "daily.csv", header=[0, 1], index_col=0)["attention"]
    ref = pd.read_csv(OUTPUT / "v1_daily.csv", index_col=0)
    np.testing.assert_allclose(daily["V1"], ref, atol=1e-10, rtol=0)
    groups = {name: daily[name] for name in daily.columns.unique(level=0)}
    groups["original_attention"] = first
    starts = np.random.default_rng(202604).integers(0, 504, (5000, 26))
    days = ((starts[:, :, None] + np.arange(20)) % 504).reshape(5000, -1)[:, :504]
    summary = []
    for name, frame in groups.items():
        diff = (groups["corr_vol"] - frame).to_numpy()
        assert diff.shape == (504, 5) and np.isfinite(diff).all()
        low, high = np.quantile(diff.mean(1)[days].mean(1), [0.025, 0.975])
        summary.append(dict(model=name, score=frame.values.mean(), gain=diff.mean(),
                            low=low, high=high, wins=(diff.mean(0) > 0).sum()))
    table = pd.DataFrame(summary)
    table.to_csv(DEST / "summary.csv", index=False)
    print(table.to_string(index=False))


def run():
    torch.set_num_threads(3)
    raw, y = returns()
    check_tokens(raw)
    x_frame, y_frame = load_raw()
    params = pd.read_csv(DEST / "parameters.csv")
    daily = pd.read_csv(DEST / "daily.csv", header=[0, 1], index_col=0)
    np.testing.assert_array_equal(daily.index, np.arange(250, 754))
    contributions = []
    for fold, train, test in [*splits(), ("full", np.arange(50), np.arange(50))]:
        full = fold == "full"
        tag = "submission" if full else f"fold_{fold}"
        A, beta = load_params(DEST / f"{tag}.csv")
        check_stiefel(A)
        w = A @ beta
        sample = raw[:, train]
        theta = params.loc[params.fold == str(fold)].iloc[:, 2:].to_numpy()
        if fold == 0:
            check_inner(sample, theta)
        prior, coefficients = anchor(fold, train)
        expected = mix(fit_direction(training_data(sample), theta), prior @ coefficients)
        np.testing.assert_allclose(w / np.linalg.norm(w), expected, atol=1e-12, rtol=0)
        # 独立使用 V1 的日期与股票排列方式读取导出的提交文件。
        X, _ = make_samples(x_frame.iloc[test], y_frame.iloc[test])
        pred = (X @ A @ beta).reshape(504, len(test))
        score = cosine(pred, y[:, test])
        if full:
            print("全量训练得分", score.mean())
            continue
        np.testing.assert_allclose(score, daily["corr_vol", str(fold)], atol=1e-11, rtol=0)
        for model, vector in [("V1", prior @ coefficients), ("corr_vol", w)]:
            u = (X @ vector).reshape(pred.shape)
            norm = np.linalg.norm(u, axis=1) * np.linalg.norm(y[:, test], axis=1)
            total = 0
            for start, end in [(0,5), (5,20), (20,60), (60,120), (120,250)]:
                partial = (X[:, start:end] @ vector[start:end]).reshape(pred.shape)
                effect = ((partial * y[:, test]).sum(1) / norm).mean()
                total += effect
                contributions.append(dict(fold=fold, model=model, start=start+1, end=end,
                                          score=effect, per_day=effect/(end-start)))
            np.testing.assert_allclose(total, daily[model, str(fold)].mean(), atol=1e-11)
    parts = pd.DataFrame(contributions)
    parts.to_csv(DEST / "lag_contributions.csv", index=False)
    print(parts.groupby(["start", "model"]).score.mean().unstack())
    calculate_intervals(daily)


if __name__ == "__main__":
    run()
