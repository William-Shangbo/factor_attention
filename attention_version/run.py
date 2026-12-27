import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cosine_similarity

from .data import OUTPUT, cosine, returns, splits
from .model import Model, features, prepare


CONFIGS = {
    "attention": (40, 250, (5, 20), True),
    "extended": (40, 100, (5, 20), True),
    "half": (20, 250, (5, 20), True),
    "weekly": (40, 250, (5,), True),
    "monthly": (40, 250, (20,), True),
    "no_rms": (40, 250, (5, 20), False),
    "uniform": (40, 250, (5, 20), True),
}


def subset(data, stocks, start):
    return [(x[start:, stocks], mask[start:]) for x, mask in data]


def fit(groups, raw, train, hold, name, epochs, seed, select):
    _, first, periods, rms = CONFIGS[name]
    start = first - 100
    data = prepare(groups, train, start, periods, rms)
    train_x = subset(data, train, start)
    train_y = raw[first:, train]
    hold_x = subset(data, hold, 150)
    torch.manual_seed(seed)
    model = Model(len(periods), name == "uniform")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    best = -np.inf
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred = model(train_x)
        loss = 1 - cosine_similarity(pred, train_y, dim=1).mean()
        if not torch.isfinite(loss):
            raise ValueError("训练损失异常")
        loss.backward()
        optimizer.step()
        if select:
            with torch.no_grad():
                score = cosine_similarity(model(hold_x), raw[250:, hold], dim=1).mean().item()
            if score > best:
                best, best_epoch = score, epoch
    if select:
        return best_epoch
    with torch.no_grad():
        pred = model(hold_x).numpy()
        train_score = cosine(model(subset(data, train, 150)).numpy(), raw[250:, train].numpy()).mean()
    return pred, train_score


def run():
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True)
    x, y = returns()
    raw = torch.tensor(x, dtype=torch.float32)
    groups = {p: features(raw, p) for p in (5, 20)}
    logs, records = [], {}
    for fold, ids, test in splits():
        for name, (size, first, periods, rms) in CONFIGS.items():
            train = ids[:size]
            cut = size * 4 // 5
            predictions = []
            for seed in (17, 29):
                epochs = fit(groups, raw, train[:cut], train[cut:], name, 24, seed, True)
                pred, train_score = fit(groups, raw, train, test, name, epochs, seed, False)
                predictions.append(pred)
                logs.append(dict(fold=fold, model=name, seed=seed, epochs=epochs,
                                 train_score=train_score, test_score=cosine(pred, y[:, test]).mean(),
                                 train=" ".join(map(str, train)), test=" ".join(map(str, test))))
            # 对同一划分的两个种子分别评分，再取均值。
            scores = np.mean([cosine(p, y[:, test]) for p in predictions], axis=0)
            records[(name, fold)] = scores
            print(fold, name, scores.mean(), flush=True)
    pd.DataFrame(logs).to_csv(OUTPUT / "runs.csv", index=False)
    daily = pd.DataFrame(records, index=range(250, 754))
    daily.columns.names = ["model", "fold"]
    daily.to_csv(OUTPUT / "daily.csv", index_label="day")


if __name__ == "__main__":
    run()
