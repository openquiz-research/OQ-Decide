from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from oqd.network import MODEL, PERSON

TEST_TEXTS = 64
NOTHING, LABELS, SIMULATED, ANSWERS = range(4)


@dataclass
class Mix:
    evidence: tuple[float, ...] = (0.15, 0.25, 0.25, 0.35)
    large: float = 0.3
    people: float = 0.4
    stream: float = 0.5
    lift: float = 5.0


FIRST = Mix(evidence=(0.2, 0.1, 0.3, 0.4), people=0.0)


def cut(values: np.ndarray, at: np.ndarray) -> list[np.ndarray]:
    return [values[a:b] for a, b in zip(at[:-1], at[1:])]


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def centered(x: np.ndarray) -> np.ndarray:
    return x - x.mean(-1, keepdims=True)


def fit_errors(z: np.ndarray, gold: np.ndarray, V: np.ndarray, W: np.ndarray) -> np.ndarray:
    k = len(W)
    Z = centered(np.maximum(z, -12.0))
    X = np.stack([centered(np.eye(k)[gold]), centered((W @ W.T)[gold]), centered(V @ W.T)], -1)
    A = np.concatenate([X.reshape(-1, 3), np.tile(np.eye(k), (len(gold), 1))], 1)
    ridge = np.diag([0.1] * 3 + [1.0] * k)
    c = np.linalg.solve(A.T @ A + ridge, A.T @ Z.reshape(-1))
    fitted = (A @ c).reshape(Z.shape)
    scale = (Z * fitted).sum(1) / ((fitted * fitted).sum(1) + 1e-3)
    noise = Z - scale[:, None] * fitted
    return np.array([*c[:3], c[3:].std(), noise.std(), np.clip(scale, 0, 3).std()])


def draw_errors(rng, parameters, gold, V, W) -> np.ndarray:
    a, b, c, option, noise, scale = parameters
    k, n = len(W), len(gold)
    z = a * np.eye(k)[gold] + b * (W @ W.T)[gold] + c * (V @ W.T) + rng.normal(size=k) * option
    z = z * np.clip(1 + scale * rng.normal(size=(n, 1)), 0, 3)
    return z + rng.normal(size=(n, k)) * noise


@dataclass
class Labeled:
    options: np.ndarray
    texts: np.ndarray
    gold: np.ndarray
    answers: np.ndarray | None


class Tasks:
    def __init__(self, pack: str | Path, spaces: list[str], mix: Mix, seed: int = 0):
        pack = Path(pack)
        self.mix, self.rng = mix, np.random.default_rng(seed)
        self.spaces = [
            tuple(np.load(pack / f"{kind}_{space}.npy") for kind in ("texts", "options"))
            for space in spaces
        ]
        self.space = self.spaces[0]
        z = np.load(pack / "index.npz")

        texts = cut(z["text"], z["text_at"])
        self.sources, weight, k = [], [], 0
        for size, plain in zip(z["size"], z["plain"]):
            lists = texts[k : k + size]
            self.sources.append((z["label"][k : k + size], lists, bool(plain)))
            k += size
            amount = min(sum(map(len, lists)), 4000) ** 0.25 * np.log2(size + 1)
            weight.append(amount * (0.3 if plain else 1.0))
        weight = np.array(weight) * z["learnable"]
        self.weight = weight / weight.sum()

        self.large_weight = {}
        for options in (4, 16, 64):
            n = np.array([sum(sorted(map(len, s[1]))[::-1][:options]) for s in self.sources])
            w = weight * (n >= 600) * np.minimum(1, n / 1500)
            self.large_weight[options] = w / w.sum() if w.sum() else self.weight

        self.labeled, weight = [], []
        for name, options, x, gold, learnable in zip(
            z["task"],
            cut(z["task_opt"], z["task_opt_at"]),
            cut(z["task_text"], z["task_text_at"]),
            cut(z["task_y"], z["task_text_at"]),
            z["task_learnable"],
        ):
            if len(gold) < 16:
                continue
            file = pack / "answers" / f"{name}.npy"
            answers = np.load(file).astype(np.float32) if file.exists() else None
            self.labeled.append(Labeled(options, x, gold, answers))
            weight.append(len(gold) ** 0.25 * np.log2(len(options) + 1) * learnable)
        self.labeled_weight = np.array(weight)
        self.answered = np.array([s.answers is not None for s in self.labeled], bool)

        V, W = (x.astype(np.float32) for x in self.spaces[0])
        self.errors = [
            (len(s.options), fit_errors(s.answers, s.gold, V[s.texts], W[s.options]))
            for s in self.labeled
            if s.answers is not None and len(s.options) <= 24 and len(s.gold) >= 30
        ]

    def simulate(self, gold, texts, options) -> np.ndarray:
        rng, k = self.rng, len(options)
        V, W = (x[i].astype(np.float32) for x, i in zip(self.spaces[0], (texts, options)))
        if self.errors:
            distance = [abs(np.log(n / k)) + 0.5 * rng.random() for n, _ in self.errors]
            z = draw_errors(rng, self.errors[int(np.argmin(distance))][1], gold, V, W)
            if k > 24:
                near = V @ W.T
                z = np.where(near >= np.partition(near, -20, 1)[:, -20:-19], z, -25.0)
            return z
        similar = W @ W.T
        sharp, noise = rng.uniform(3, 12), rng.uniform(0.5, 3.0)
        z = similar[gold] * sharp + np.eye(k)[gold] * rng.uniform(0, 4)
        z = z + rng.gumbel(size=z.shape) * noise * 0.5 + rng.normal(size=k) * noise * 0.3
        return z * rng.uniform(0.7, 3.0)

    def evidence(self, kind, gold, z, Y, source) -> None:
        rng, mix, rows = self.rng, self.mix, np.arange(len(gold))
        if kind == LABELS:
            most = [1, 2, 4, 8, 16, 32, 10**6] if mix.people else [1, 2, 4, 8, 16]
            i = self.first_of_each(gold, rng.choice(most))
            Y[i, gold[i]], source[i] = 1, MODEL
        elif kind in (SIMULATED, ANSWERS):
            z[rows, gold] += mix.lift * rng.uniform() * (rng.random() < 0.6)
            asked = np.ones(len(gold), bool)
            if rng.random() >= 0.5:
                asked = rng.random(len(gold)) < np.exp(rng.uniform(np.log(0.03), 0))
            Y[rows[asked], : z.shape[1]] = softmax(z)[asked]
            source[rows[asked]] = MODEL
        if not mix.people or kind == NOTHING:
            return
        if kind != LABELS and rng.random() > mix.people:
            return
        if rng.random() < 0.6:
            i = rng.permutation(len(gold))[: int(np.exp(rng.uniform(np.log(5), np.log(300))))]
            if kind == LABELS:
                Y[:], source[:] = 0, 0
        elif kind == LABELS:
            source[source > 0] = PERSON
            return
        else:
            order = rng.permutation(len(gold))
            i = order[self.first_of_each(gold[order], rng.choice([1, 2, 4, 8, 16]))]
        Y[i] = 0
        Y[i, gold[i]], source[i] = 1, PERSON

    @staticmethod
    def first_of_each(gold: np.ndarray, m: int) -> np.ndarray:
        seen, out = {}, []
        for i, c in enumerate(gold):
            seen[c] = seen.get(c, 0) + 1
            if seen[c] <= m:
                out.append(i)
        return np.array(out, int)

    def from_options(self, N: int, K: int, kind: int):
        rng = self.rng
        while True:
            weight = self.large_weight[K] if N > 512 else self.weight
            labels, lists, plain = self.sources[rng.choice(len(self.sources), p=weight)]
            if plain and not kind:
                continue
            k = np.exp(rng.uniform(np.log(2), np.log(K + 1)))
            k = int(np.clip(k, 2, min(K, len(labels))))
            pick = rng.permutation(len(labels))[:k]
            if N > 512:
                pick = rng.permutation(np.argsort([-len(x) for x in lists], kind="stable")[:K])
                pick = pick if rng.random() < 0.7 else pick[: max(2, k)]
                k = len(pick)
            test, train, used = [], [], set()
            shares = rng.dirichlet(np.full(k, rng.choice([0.5, 1.0, 3.0, 20.0])))
            amount = rng.choice([0.25, 0.5, 1.0] if N <= 512 else [0.3, 1.0, 1.0])
            for j, option in enumerate(pick):
                x = rng.permutation(lists[option])[:N].tolist()
                x = [i for i in x if not (i in used or used.add(i))]
                held = 0 if len(x) < 2 else max(1, len(x) // 3)
                if N > 512:
                    held = min(held, 2 * TEST_TEXTS // k + 1)
                test += [(i, j) for i in x[:held]]
                train += [(i, j) for i in x[held:][: int(np.ceil(shares[j] * N * amount))]]
            train = [train[i] for i in rng.permutation(len(train))[:N]]
            if self.mix.people and rng.random() < self.mix.stream:
                test = self.with_shares_of(train, test, k)
            else:
                test = [test[i] for i in rng.permutation(len(test))[:TEST_TEXTS]]
            if len(test) >= 2 and len(train) >= 4:
                break
        (x, gold), (x_test, gold_test) = (np.array(a).T for a in (train, test))
        z = self.simulate(gold, x, labels[pick]) if kind >= SIMULATED else None
        return self.assemble(N, K, kind, labels[pick], x, gold, x_test, gold_test, z)

    def with_shares_of(self, train, test, k: int):
        shares = np.bincount([j for _, j in train], minlength=k) + 1e-9
        want = self.rng.multinomial(TEST_TEXTS, shares / shares.sum())
        out = []
        for i in self.rng.permutation(len(test)):
            if want[test[i][1]] > 0:
                out.append(test[i])
                want[test[i][1]] -= 1
        return out

    def from_labeled(self, N: int, K: int, kind: int):
        rng = self.rng
        weight = self.labeled_weight * (self.answered if kind == ANSWERS else 1)
        while True:
            s = self.labeled[rng.choice(len(self.labeled), p=weight / weight.sum())]
            k = len(s.options)
            keep = np.arange(k)
            if k > K or (k > 4 and rng.random() < 0.5):
                keep = np.sort(rng.permutation(k)[:K])
            if len(keep) > 6 and rng.random() < 0.5:
                keep = keep[: max(3, int(rng.uniform(0.4, 1.0) * len(keep)))]
            if k > 8 and rng.random() < 0.5:
                size = int(np.exp(rng.uniform(np.log(2), np.log(min(k, K) + 0.99))))
                keep = np.sort(rng.permutation(k)[:size])
            new = np.full(k, -1)
            new[keep] = np.arange(len(keep))
            i = rng.permutation(np.flatnonzero(new[s.gold] >= 0))
            held = max(1, min(TEST_TEXTS, len(i) // 3))
            test, train = i[:held], i[held : held + N]
            test = test[~np.isin(s.texts[test], s.texts[train])]
            if len(train) >= 4 and len(test):
                break
        x, gold, options = s.texts[train], new[s.gold[train]], s.options[keep]
        z = None
        if kind == ANSWERS:
            z = s.answers[train][:, keep] * rng.uniform(0.7, 1.3)
        elif kind == SIMULATED:
            z = self.simulate(gold, x, options)
        return self.assemble(N, K, kind, options, x, gold, s.texts[test], new[s.gold[test]], z)

    def assemble(self, N, K, kind, options, x, gold, x_test, gold_test, z):
        texts, names = self.space
        d = texts.shape[1]
        V, W = np.zeros((N, d), np.float32), np.zeros((K, d), np.float32)
        V_test, y_test = np.zeros((TEST_TEXTS, d), np.float32), np.full(TEST_TEXTS, -1)
        V[: len(x)], W[: len(options)] = texts[x], names[options]
        V_test[: len(x_test)], y_test[: len(x_test)] = texts[x_test], gold_test
        Y, source = np.zeros((N, K), np.float32), np.zeros(N, np.float32)
        self.evidence(kind, gold, z, Y, source)
        text_mask, option_mask = np.arange(N) < len(x), np.arange(K) < len(options)
        return V, W, text_mask, option_mask, Y, source, V_test, y_test

    def batch(self, size: int = 16) -> list[np.ndarray]:
        rng, mix = self.rng, self.mix
        self.space = self.spaces[rng.integers(len(self.spaces))]
        N = int(rng.choice([64, 192, 512]))
        K = int(rng.choice([4, 16, 64], p=[0.25, 0.4, 0.35]))
        kind = int(rng.choice(4, p=mix.evidence))
        if rng.random() < mix.large:
            N = 1536
            kind = int(rng.choice(3, p=[0.1, 0.25, 0.65] if mix.people else [0.15, 0, 0.85]))
        if kind == ANSWERS and not self.answered.any():
            kind = SIMULATED
        size = max(1, min(size, 2**18 // (N * K)))
        tasks = []
        for _ in range(size):
            labeled = kind == ANSWERS or (N <= 512 and self.labeled and rng.random() < 0.5)
            draw = self.from_labeled if labeled else self.from_options
            tasks.append(draw(N, K, kind))
        return [np.stack(x) for x in zip(*tasks)]
