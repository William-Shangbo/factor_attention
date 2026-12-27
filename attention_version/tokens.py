import numpy as np
from data_preprocessor import CorrelationVolatilityTokenizer, QRTAttentionTokenBuilder, RollingReturnWindows
from scipy.special import softmax


def windows(raw):
    return RollingReturnWindows(250).transform(raw)


def tokens(x, market, period):
    return CorrelationVolatilityTokenizer(period).transform(x, market)


def states(x, market):
    return QRTAttentionTokenBuilder((5, 20)).transform(x, market)


def attention(state, params):
    c_sim, v_sim, c_bias, v_bias = params
    corr, vol = state
    c, v = corr[..., 1:], vol[..., 1:]
    score = -c_sim * (c - corr[..., :1])**2 - v_sim * (v - vol[..., :1])**2
    score += c_bias * c + v_bias * v
    return softmax(score, axis=-1)


def gate(features, params):
    shape = (*features[5][0].shape[:2], 250)
    result = np.ones(shape)
    for period, theta in zip((5, 20), params, strict=True):
        a = attention(features[period], theta)
        n = a.shape[-1]
        result[..., period:(n+1)*period] += 0.5 * np.repeat(a * n - 1, period, axis=-1)
    return result
