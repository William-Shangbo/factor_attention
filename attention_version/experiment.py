import numpy as np
import pandas as pd
import torch

from .data import OUTPUT, cosine, splits, returns
from .export import anchor, rotate, save_params
from .learn import learn, training_data, fit_direction
from .tokens import windows, attention


DEST = OUTPUT / "corr_vol"


def mix(direction, reference):
    w = 0.9 * direction + 0.1 * reference / np.linalg.norm(reference)
    return w / np.linalg.norm(w)


def explain(features, params, fold):
    rows = []
    for period, theta in zip((5, 20), params, strict=True):
        c, v = features[period]
        a = attention((c, v), theta)
        for name, values in (("correlation", c), ("log_vol", v)):
            key = values[..., 1:]
            query = values[..., :1]
            for bucket, mask in (("low", query <= np.quantile(query, 0.25)),
                                 ("high", query >= np.quantile(query, 0.75))):
                idx = mask[..., 0]
                weighted = (key[idx]*a[idx]).sum(-1).mean()
                simple = key[idx].mean()
                rows.append(dict(fold=fold, period=period, variable=name, current=bucket,
                                 query=query[idx].mean(), equal=simple, weighted=weighted,
                                 change=weighted-simple))
    return rows


def run():
    torch.set_num_threads(3)
    raw, y = returns()
    DEST.mkdir(parents=True, exist_ok=True)
    details, daily, parameters, summaries = [], {}, [], []
    for fold, train, test in [*splits(), ("full", np.arange(50), np.arange(50))]:
        sample = raw[:, train]
        A, beta = anchor(fold, train)
        base = A @ beta
        theta = learn(sample)
        data = training_data(sample)
        details.extend(explain(data[0], theta, fold))
        for p, row in zip((5, 20), theta, strict=True):
            parameters.append(dict(fold=fold, days=p, corr_distance=row[0], vol_distance=row[1],
                                   corr_bias=row[2], vol_bias=row[3]))
        w = fit_direction(data, theta)
        fixed = mix(w, base)
        a, b = rotate((A, beta), fixed, sample)
        file = "submission.csv" if fold == "full" else f"fold_{fold}.csv"
        err = save_params(DEST / file, a, b)
        variants = {"V1":base, "unmixed":w, "corr_vol":a@b}
        # 分开衡量个股尺度、日期尺度、共同变动和时间权重的影响。
        history = windows(sample)
        target = sample[250:]
        std = sample.std(0, ddof=1)
        for name, response in [
            ("raw_product", target),
            ("stock_scale", target / std**2),
            ("day_scale", target / std**2 / np.linalg.norm(target, axis=1, keepdims=True)),
        ]:
            direction = np.einsum("ijk,ij->k", history, response)
            variants[name] = mix(direction / np.linalg.norm(direction), base)
        for which, mask in {"uniform": [0,0,0,0], "corr": [1,0,1,0], "vol": [0,1,0,1]}.items():
            variants[which] = mix(fit_direction(data, theta * mask), base)
        variants["without_pca"] = mix(fit_direction(training_data(sample, common=False), theta), base)
        hist = windows(raw[:, test])
        scores = {}
        for name, weight in variants.items():
            score = cosine(hist @ weight, y[:, test])
            scores[name] = score.mean()
            if fold != "full":
                daily[(name, fold)] = score
        summaries.append(dict(fold=fold, orthogonality=err, **scores))
        print(fold, scores, theta, flush=True)
    pd.DataFrame(summaries).to_csv(DEST / "folds.csv", index=False)
    pd.DataFrame(details).to_csv(DEST / "states.csv", index=False)
    pd.DataFrame(parameters).to_csv(DEST / "parameters.csv", index=False)
    df = pd.DataFrame(daily, index=range(250,754))
    df.columns.names = ["model", "fold"]
    df.to_csv(DEST / "daily.csv", index_label="day")


if __name__ == "__main__":
    run()
