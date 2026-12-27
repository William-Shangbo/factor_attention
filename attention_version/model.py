import torch
from data_preprocessor.torch_tokens import QRTSequenceTokenBuilder
from torch import nn


def features(raw, period):
    return QRTSequenceTokenBuilder(period).transform(raw)


def prepare(groups, ids, start, periods, use_rms):
    return QRTSequenceTokenBuilder.standardize(groups, ids, start, periods, use_rms)


class Attention(nn.Module):
    def __init__(self, uniform):
        super().__init__()
        self.uniform = uniform
        if not uniform:
            self.query = nn.Linear(3, 8)
            self.key = nn.Linear(3, 8, bias=False)
        self.value = nn.Linear(3, 8)

    def forward(self, x, valid):
        current, past = x[:, :, 0], x[:, :, 1:]
        if self.uniform:
            scores = torch.zeros_like(past[..., 0])
        else:
            # 结合矩阵乘法，避免为每个历史片段存储八维键向量。
            query = self.query(current) @ self.key.weight
            scores = (past * query.unsqueeze(-2)).sum(-1) / (8 ** 0.5)
        weights = scores.masked_fill(~valid[:, None, 1:], -torch.inf).softmax(-1)
        context = self.value((weights.unsqueeze(-2) @ past).squeeze(-2))
        return torch.cat([current, context], -1), weights


class Model(nn.Module):
    def __init__(self, count, uniform=False):
        super().__init__()
        self.groups = nn.ModuleList(Attention(uniform) for _ in range(count))
        self.predict = nn.Linear(11 * count, 1)

    def forward(self, data):
        parts = [layer(x, valid)[0] for layer, (x, valid) in zip(self.groups, data, strict=True)]
        return self.predict(torch.cat(parts, -1)).squeeze(-1)
