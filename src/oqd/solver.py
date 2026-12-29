from __future__ import annotations

import numpy as np
import torch

SCALE = 15.0
_LOW = -1e9


def masked_log_softmax(z: torch.Tensor, mask: torch.Tensor, dim: int = 2) -> torch.Tensor:
    z = z.masked_fill(~mask, _LOW)
    return torch.where(mask, z - z.logsumexp(dim, keepdim=True), torch.zeros_like(z))


def probabilities(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_log_softmax(z, mask).exp() * mask


def ridge_fit(V, W0, option_mask, Y, weight, ridge=0.1, scale=SCALE, steps=30):
    n = weight.sum(1).clamp(min=1.0)[:, None, None]
    mask = option_mask[:, None].expand(Y.shape)
    w = weight[..., None]
    mean = (V * w).sum(1, keepdim=True) / n
    X = scale * (V - mean) * w
    lipschitz = (X @ X.transpose(1, 2)).square().sum((1, 2), keepdim=True).sqrt() / n
    step = 2.0 / (lipschitz + 1.0)
    keys = keys_ahead = W0
    bias = bias_ahead = V.new_zeros(V.shape[0], 1, W0.shape[1])
    for i in range(steps):
        error = (probabilities(X @ keys_ahead.transpose(1, 2) + bias_ahead, mask) - Y) * w / n
        gradient = error.transpose(1, 2) @ X + ridge * (keys_ahead - W0)
        new_keys = keys_ahead - step * gradient
        new_bias = bias_ahead - step * error.sum(1, keepdim=True)
        momentum = i / (i + 3.0)
        keys_ahead = new_keys + momentum * (new_keys - keys)
        bias_ahead = new_bias + momentum * (new_bias - bias)
        keys, bias = new_keys, new_bias
    bias = bias - scale * mean @ keys.transpose(1, 2)
    return keys * option_mask[..., None], bias * option_mask[:, None]


def balance(log_p, weight, mask, shares, steps=15):
    rows = torch.where(weight > 0, 0.0, _LOW)[..., None]
    log_n = weight.sum(1).clamp(min=1.0).log()[:, None, None]
    shift = log_p.new_zeros(log_p.shape[0], 1, log_p.shape[2])
    for _ in range(steps):
        current = (masked_log_softmax(log_p + shift, mask) + rows).logsumexp(1, keepdim=True)
        shift = shift + shares.log() - (current - log_n)
    return probabilities(log_p + shift, mask)


def hand_designed_fit(V, W0, text_mask, option_mask, Y, weight, scale=SCALE):
    mask = text_mask[..., None] & option_mask[:, None]
    k = option_mask.sum(1)[:, None, None]
    weight = weight * text_mask
    answered = (weight.sum(1) > 0).float()[:, None]
    from_names = probabilities(scale * (V @ W0.transpose(1, 2)), mask)
    weight = weight * answered + text_mask * (1 - answered)
    Y = Y * answered[..., None] + from_names * (1 - answered[..., None])
    trust = 0.5 * answered[..., None]
    n = weight.sum(1).clamp(min=1.0)[:, None, None]

    def balanced(P):
        shares = trust * (P * weight[..., None]).sum(1, keepdim=True) / n + (1 - trust) / k
        shares = torch.where(option_mask[:, None], shares, torch.ones_like(shares))
        return balance((P + 1e-3).log(), weight, mask, shares)

    keys, bias = ridge_fit(V, W0, option_mask, balanced(Y), weight, 0.1, scale)
    P = probabilities(scale * (V @ keys.transpose(1, 2)) + bias, mask) * (Y + 1e-2) * mask
    P = P / P.sum(2, keepdim=True).clamp(min=1e-9)
    return ridge_fit(V, W0, option_mask, balanced(P), weight, 0.03, scale)


def refit_biases(z, checked, Y, mask, strength=0.35, steps=30):
    n = checked.sum(1).clamp(min=1.0)[:, None, None]
    ridge = strength / n.sqrt()
    step = 1.0 / (0.5 + ridge)
    options = mask.any(1, keepdim=True)
    w = checked[..., None] / n
    bias = ahead = z.new_zeros(z.shape[0], 1, z.shape[2])
    for i in range(steps):
        gradient = ((probabilities(z + ahead, mask) - Y) * w).sum(1, keepdim=True) + ridge * ahead
        new = ahead - step * gradient * options
        ahead = new + i / (i + 3.0) * (new - bias)
        bias = new
    return bias


def exact_fit(V: np.ndarray, Y: np.ndarray, W0: np.ndarray, ridge: float, scale: float = SCALE):
    V, Y, W0 = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (V, Y, W0))
    W = W0.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([W], max_iter=60, history_size=20, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        cross_entropy = -(Y * (scale * V @ W.T).log_softmax(1)).sum() / len(V)
        value = cross_entropy + ridge / 2 * (W - W0).square().sum()
        value.backward()
        return value

    optimizer.step(loss)
    return W.detach().numpy()
