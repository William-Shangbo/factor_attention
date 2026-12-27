from dataclasses import dataclass

import numpy as np
from data_preprocessor import QRTCommonModeBuilder, QRTResidualTokenBuilder, ResidualTokens
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import softmax

from benchmark.model import StiefelFactorModel
from .export import rotate
from .tokens import windows


def normalize(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("预测方向必须是有限的非零向量")
    return vector / length


def cosine_direction(factors, residual, noise_ratio, iterations=5):
    h = windows(factors)
    future = factors[250:]
    residual_var = (residual * residual).sum(axis=1)
    residual_var = noise_ratio * (0.4 * residual_var.mean() + 0.6 * residual_var)
    residual_history = windows(residual_var[:, None])[:, 0, :]
    target_norm = np.sqrt((future * future).sum(axis=1) + residual_var[250:])
    product = np.einsum("ijk,ij->ik", h, future / target_norm[:, None])
    start = normalize(product.mean(axis=0))

    def objective(vector):
        prediction = h @ vector
        norm_squared = (prediction * prediction).sum(axis=1)
        norm_squared += residual_history @ (vector * vector)
        score = (product @ vector) / np.sqrt(norm_squared)
        derivative = np.einsum("ijk,ij->ik", h, prediction)
        derivative += residual_history * vector
        gradient = product / np.sqrt(norm_squared[:, None])
        gradient -= derivative * (score / norm_squared)[:, None]
        return -score.mean(), -gradient.mean(axis=0)

    fitted = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iterations, "ftol": 1e-12},
    )
    if not np.isfinite(fitted.fun) or (not fitted.success and fitted.status != 1):
        raise RuntimeError(f"方向优化失败: {fitted.message}")
    return normalize(fitted.x)


def common_direction(raw):
    common, residual = QRTCommonModeBuilder().transform(raw)
    return cosine_direction(common, residual, noise_ratio=0.7)


def robust_direction(raw):
    common, residual = QRTCommonModeBuilder(components=4, clip_scale=4).transform(raw)
    return cosine_direction(common, residual, noise_ratio=1.0)


@dataclass(frozen=True)
class ResidualAttentionTrainer:
    weekly: float = 0.5
    monthly: float = 0.5
    attention_scale: float = 0.35

    def weights(self, tokens: ResidualTokens):
        corr = tokens.weekly_similarity
        energy = tokens.monthly_log_energy
        weekly = self.weekly * (corr[..., 1:] - corr[..., :1]) ** 2
        monthly = -self.monthly * (energy[..., 1:] - energy[..., :1]) ** 2
        return 49 * softmax(weekly, axis=-1), 11 * softmax(monthly, axis=-1)

    def residual_direction(self, tokens: ResidualTokens):
        products = tokens.history * tokens.targets[..., None]
        direction = products.sum(axis=(0, 1))
        for period, weights in zip((5, 20), self.weights(tokens), strict=True):
            stop = (weights.shape[-1] + 1) * period
            blocks = products[:, :, period:stop].reshape(*weights.shape, period)
            direction[period:stop] += 0.5 * np.einsum(
                "ijk,ijkl->kl", weights - 1, blocks
            ).ravel()
        return gaussian_filter1d(normalize(direction), 1)

    def fit_direction(self, raw):
        tokens = QRTResidualTokenBuilder().transform(raw)
        base = 0.67 * common_direction(raw) + 0.33 * robust_direction(raw)
        return normalize(base + self.attention_scale * self.residual_direction(tokens))

    def fit(self, raw, reference: StiefelFactorModel) -> StiefelFactorModel:
        base = reference.A, reference.beta
        return StiefelFactorModel(*rotate(base, self.fit_direction(raw), raw))


def train_direction(raw, weekly=0.5, monthly=0.5, attention_scale=0.35):
    return ResidualAttentionTrainer(weekly, monthly, attention_scale).fit_direction(raw)
