import numpy as np
import pandas as pd

from benchmark.benchmark import ROOT, load_raw, make_samples
from benchmark.model import StiefelFactorModel, check_stiefel, cosine
from .data import OUTPUT
from .tokens import windows


def load_params(path):
    model = StiefelFactorModel.load(path)
    return model.A, model.beta


def anchor(fold, train):
    if fold == "full":
        return load_params(ROOT / "results" / "submission.csv")
    # 使用原组的训练股票核验保存的参数，避免混用不同股票划分。
    runs = pd.read_csv(OUTPUT / "v1_runs.csv")
    expected = runs.loc[runs.fold == fold, "score"].max()
    model = StiefelFactorModel.load(OUTPUT / "V1" / f"fold_{fold}.csv")
    x, y = load_raw()
    X, target = make_samples(x.iloc[train], y.iloc[train])
    score = cosine(model.predict(X).reshape(-1, len(train)), target.reshape(-1, len(train)))
    np.testing.assert_allclose(score.mean(), expected, atol=1e-10, rtol=0)
    return model.A, model.beta


def rotate(base, direction, raw):
    A, beta = base
    check_stiefel(A)
    src = A @ beta
    src = src / np.linalg.norm(src)
    # 秩二反对称矩阵的 Cayley 变换将原预测方向旋转到目标方向。
    dst = direction / np.linalg.norm(direction)
    dot = src @ dst
    if dot <= -1 + 1e-12:
        raise ValueError("两个方向反向，Cayley 变换无定义")
    skew = (np.outer(dst, src) - np.outer(src, dst)) / (1 + dot)
    ident = np.eye(250)
    new_A = np.linalg.solve(ident - skew, (ident + skew) @ A)
    check_stiefel(new_A)
    pred = windows(raw) @ dst
    scale = np.sum(raw[250:] * pred) / np.sum(pred**2)
    if scale <= 0:
        raise ValueError("训练方向与目标反向")
    new_beta = scale * beta / np.linalg.norm(beta)
    np.testing.assert_allclose(new_A @ new_beta, scale * dst, rtol=0, atol=1e-12)
    return new_A, new_beta


def save_params(path, A, beta):
    return StiefelFactorModel(A, beta).save(path)
