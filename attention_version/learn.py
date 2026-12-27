import numpy as np
import torch
from data_preprocessor import QRTCorrelationSamples
from torch.nn.functional import cosine_similarity

from .tokens import gate, windows


def training_data(raw, common=True):
    return QRTCorrelationSamples(project_targets=common).build(raw)


def learn_task(raw, train, val):
    state, data = training_data(raw[:, train])
    blocks = []
    for p in (5, 20):
        c, v = state[p]
        c_key = c[..., 1:]
        v_key = v[..., 1:]
        design = np.stack([-(c_key-c[..., :1])**2, -(v_key-v[..., :1])**2, c_key, v_key], -1)
        blocks.append(torch.tensor(design.reshape(-1, design.shape[-2], 4), dtype=torch.float32))
    return (blocks, torch.tensor(data.reshape(-1, 250), dtype=torch.float32),
            torch.tensor(windows(raw[:, val]), dtype=torch.float32),
            torch.tensor(raw[250:, val], dtype=torch.float32))


def task_score(task, params):
    blocks, data, test_x, test_y = task
    total = data.sum(0)
    for p, design, theta in zip((5, 20), blocks, params, strict=True):
        n = design.shape[1]
        a = (design @ theta).softmax(-1) * n
        section = data[:, p:p*(n+1)].reshape(-1, n, p)
        summed = torch.einsum("bn,bnp->np", a-1, section).flatten()
        total = total + 0.5 * torch.nn.functional.pad(summed, (p, 250-p*(n+1)))
    pred = test_x @ (total / total.norm())
    return cosine_similarity(pred, test_y, dim=1).mean()


def learn(raw):
    # 每次仅使用本组训练股票确定注意力系数。
    ids = np.random.default_rng(877).permutation(raw.shape[1])
    tasks = [learn_task(raw, ids[~np.isin(ids, val)], val) for val in np.array_split(ids, 4)]
    theta = torch.zeros(2, 4, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=14, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        scores = torch.stack([task_score(task, theta) for task in tasks])
        loss = -scores.mean() + 0.003 * theta.square().sum()
        if not torch.isfinite(loss):
            raise ValueError("注意力参数训练异常")
        loss.backward()
        return loss

    optimizer.step(closure)
    return theta.detach().numpy().astype(float)


def fit_direction(data, params):
    state, products = data
    w = np.einsum("ijk,ijk->k", gate(state, params), products)
    return w / np.linalg.norm(w)
