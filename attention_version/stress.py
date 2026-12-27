import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from benchmark.benchmark import StiefelTrainer
from .data import OUTPUT, returns, cosine
from .tokens import windows
from .export import save_params, rotate
from .learn import learn, fit_direction, training_data
from .experiment import mix


DEST = OUTPUT / "cross_section"


def stress_splits(raw):
    # 分组仅依据首个预测日前的收益。只将股票编号交给各组模型。
    past = raw[:250]
    tree = linkage(squareform(1-np.corrcoef(past.T), checks=False), method="average")
    clusters = fcluster(tree, t=0.7, criterion="distance")
    groups = sorted((np.where(clusters == i)[0] for i in np.unique(clusters)), key=len, reverse=True)
    for i, group in enumerate(groups[:2]):
        yield f"cluster_{i+1}", np.setdiff1d(np.arange(50), group), group
    order = np.argsort(past.std(0))
    for name, group in [("volatile",order[-10:]), ("quiet", order[:10])]:
        yield name, np.setdiff1d(np.arange(50), group), group
    for i, test in enumerate(np.split(np.random.default_rng(70231).permutation(50), 2)):
        yield f"half_{i+1}", np.setdiff1d(np.arange(50), test), test


def refit(sample):
    x = windows(sample).reshape(-1,250)
    y = sample[250:].ravel()
    model, runs = StiefelTrainer().fit(x, y, sample.shape[1])
    runs = runs.rename(columns={"best_step": "step", "max_error": "error"})
    return (model.A, model.beta), runs[["seed", "score", "step", "error"]]


def run():
    import torch
    torch.set_num_threads(2)
    raw, y = returns()
    dest = DEST / "controls"
    dest.mkdir(parents=True, exist_ok=True)
    for name, tr, test in stress_splits(raw):
        sample = raw[:,tr].copy()
        print(name, test,flush=True)
        (A,b), runs = refit(sample)
        save_params(dest/f"{name}_V1.csv", A, b)
        runs.to_csv(dest/f"{name}_runs.csv",index=False)
        theta = learn(sample)
        w = mix(fit_direction(training_data(sample), theta), A@b)
        C,d = rotate((A,b),w,sample)
        save_params(dest/f"{name}_previous.csv", C, d)
        x = windows(raw[:,test])
        for model in [A@b, C@d]:
            print(cosine(x@model, y[:,test]).mean(), flush=True)


if __name__ == "__main__":
    run()
