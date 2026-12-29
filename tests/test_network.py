import numpy as np
import pytest
import torch

from oqd import compile_vectors
from oqd.network import MODEL, PERSON, CompilerNetwork, pretrained


@pytest.fixture(scope="module", params=[0, 1])
def network(request):
    return pretrained()[request.param]


def tensors(*arrays):
    return [torch.from_numpy(np.ascontiguousarray(x, np.float32)) for x in arrays]


def evidence(gold, n=60, k=5):
    rng = np.random.default_rng(1)
    table, source = np.zeros((len(gold), k)), np.zeros(len(gold))
    table[:n] = rng.dirichlet(np.ones(k), n) * 0.4 + 0.6 * np.eye(k)[gold[:n]]
    source[:n] = MODEL
    table[: n // 4], source[: n // 4] = np.eye(k)[gold[: n // 4]], PERSON
    return table, source


def scores(program, texts):
    keys, bias = program
    return torch.from_numpy(texts) @ keys.T + bias


def test_size():
    assert sum(p.numel() for n in pretrained() for p in n.parameters()) == 479_822


def test_order_of_options_does_not_matter(network, toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    order = np.array([3, 0, 4, 1, 2])
    a = network.write(*tensors(names, texts, table, source))
    b = network.write(*tensors(names[order], texts, table[:, order], source))
    assert torch.allclose(scores(a, texts)[:, order], scores(b, texts), atol=1e-3)


def test_order_of_texts_does_not_matter(network, toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    order = np.random.default_rng(2).permutation(len(texts))
    a = network.write(*tensors(names, texts, table, source))
    b = network.write(*tensors(names, texts[order], table[order], source[order]))
    assert torch.allclose(scores(a, texts), scores(b, texts), atol=1e-3)


def test_rotation_of_the_space_does_not_matter(network, toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    Q = np.linalg.qr(np.random.default_rng(3).normal(size=(48, 48)))[0].astype(np.float32)
    a = network.write(*tensors(names, texts, table, source))
    b = network.write(*tensors(names @ Q, texts @ Q, table, source))
    assert torch.allclose(scores(a, texts), scores(b, texts @ Q), atol=1e-2)


def test_padding_does_not_matter(network, toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    alone = network.write(*tensors(names, texts, table, source))
    n, k = texts.shape[0], names.shape[0]
    V, W = np.zeros((1, n + 20, 48)), np.zeros((1, k + 3, 48))
    Y, e = np.zeros((1, n + 20, k + 3)), np.zeros((1, n + 20))
    V[0, :n], W[0, :k], Y[0, :n, :k], e[0, :n] = texts, names, table, source
    V, W, Y, e = tensors(V, W, Y, e)
    text_mask, option_mask = torch.arange(n + 20)[None] < n, torch.arange(k + 3)[None] < k
    with torch.inference_mode():
        keys, bias = network(V, W, text_mask, option_mask, Y, e)[-1]
    padded = keys[0, :k], bias[0, :k]
    assert torch.allclose(scores(alone, texts), scores(padded, texts), atol=1e-3)


def test_new_network_starts_at_the_hand_designed_fit(toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    network = CompilerNetwork(human=False).eval()
    V, W, Y, e = (x[None] for x in tensors(texts, names, table, source))
    text_mask, option_mask = (
        torch.ones(1, 300, dtype=torch.bool),
        torch.ones(1, 5, dtype=torch.bool),
    )
    with torch.inference_mode():
        programs = network(V, W, text_mask, option_mask, Y, e)
    assert len(programs) == 5
    assert torch.allclose(programs[0][0], programs[-1][0], atol=1e-5)


def test_save_and_load(network, toy, tmp_path):
    names, texts, gold = toy
    network.save(tmp_path / "net.safetensors")
    again = CompilerNetwork.load(tmp_path / "net.safetensors")
    a, b = (n.write(*tensors(names, texts)) for n in (network, again))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_texts_and_answers_improve_a_program(toy):
    names, texts, gold = toy
    table, source = evidence(gold)
    from_names = ((texts - texts.mean(0)) @ names.T).argmax(1)
    from_texts = compile_vectors(names, texts)(texts).argmax(1)
    from_answers = compile_vectors(names, texts, table, source)(texts).argmax(1)
    accuracy = [np.mean(x == gold) for x in (from_names, from_texts, from_answers)]
    assert accuracy[0] < accuracy[1] <= accuracy[2] + 0.02
    assert accuracy[2] > 0.9


def test_other_dimensions():
    rng = np.random.default_rng(0)
    for d, k in ((8, 2), (300, 12)):
        p = compile_vectors(rng.normal(size=(k, d)), rng.normal(size=(50, d)))
        assert np.allclose(p(rng.normal(size=(7, d))).sum(1), 1, atol=1e-5)
