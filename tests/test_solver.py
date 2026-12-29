import numpy as np
import torch

from oqd.compiler import lower
from oqd.reader import EMBEDDING
from oqd.solver import balance, exact_fit, refit_biases, ridge_fit


def test_accelerated_steps_reach_the_optimum(toy):
    names, texts, gold = toy
    Y = torch.eye(5)[torch.from_numpy(gold)][None]
    V, W0 = torch.from_numpy(texts)[None], torch.from_numpy(names)[None]
    weight, mask = torch.ones(1, len(gold)), torch.ones(1, 5, dtype=torch.bool)
    keys, bias = ridge_fit(V, W0, mask, Y, weight, ridge=0.1, steps=2000)
    p = (15 * V @ keys.transpose(1, 2) + bias).softmax(2)
    X = 15 * (V - V.mean(1, keepdim=True))
    gradient = (p - Y).transpose(1, 2) @ X / len(gold) + 0.1 * (keys - W0)
    assert gradient.abs().max() < 1e-3
    assert (p - Y).mean(1).abs().max() < 1e-3


def test_without_answers_the_names_stay(toy):
    names, texts, _ = toy
    V, W0 = torch.from_numpy(texts)[None], torch.from_numpy(names)[None]
    mask = torch.ones(1, 5, dtype=torch.bool)
    keys, _ = ridge_fit(V, W0, mask, torch.zeros(1, 300, 5), torch.zeros(1, 300))
    assert torch.allclose(keys, W0, atol=1e-5)


def test_balance_reaches_the_shares():
    log_p = torch.randn(1, 200, 4).log_softmax(2)
    shares = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]])
    P = balance(log_p, torch.ones(1, 200), torch.ones(1, 200, 4, dtype=torch.bool), shares, 50)
    assert torch.allclose(P.mean(1), shares[0], atol=1e-3)
    assert torch.allclose(P.sum(2), torch.ones(1, 200), atol=1e-5)


def test_biases_move_only_with_checked_texts():
    z, mask = torch.randn(1, 50, 3), torch.ones(1, 50, 3, dtype=torch.bool)
    Y = torch.eye(3)[torch.zeros(50, dtype=torch.long)][None]
    assert refit_biases(z, torch.zeros(1, 50), Y, mask).abs().max() == 0
    bias = refit_biases(z, torch.ones(1, 50), Y, mask)[0, 0]
    assert bias[0] > 0 > bias[1:].max()


def test_exact_fit_learns_a_separable_task(toy):
    names, texts, gold = toy
    keys = exact_fit(texts, np.eye(5)[gold], names, 0.01)
    assert np.mean((texts @ keys.T).argmax(1) == gold) > 0.95


def test_lowering_folds_the_standardization_into_the_program():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 3, 400)
    final = rng.normal(size=(400, EMBEDDING))
    final /= np.linalg.norm(final, axis=1, keepdims=True)
    layers = 7 + 30 * (np.eye(3)[gold] @ rng.normal(size=(3, 16)) + rng.normal(size=(400, 16)))
    vectors = np.concatenate([final, layers], 1).astype(np.float32)
    names = rng.normal(size=(3, EMBEDDING)).astype(np.float32)
    names /= np.linalg.norm(names, axis=1, keepdims=True)
    keys, bias = lower(np.eye(3, dtype=np.float32)[gold], names, vectors)
    assert keys.shape == (3, EMBEDDING + 16) and bias.shape == (3,)
    assert np.mean((vectors @ keys.T + bias).argmax(1) == gold) > 0.95
