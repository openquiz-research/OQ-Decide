from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from . import network
from .embedders import Embedder, unit
from .models import WEIGHTS
from .network import MODEL, NONE, PERSON, CompilerNetwork
from .program import Program, softmax
from .reader import EMBEDDING, Reader
from .solver import SCALE, exact_fit
from .teacher import Teacher

READ_BY_NETWORK = 3000
RIDGE = 0.01
LAYER_SHARE = 0.6

Answer = str | Mapping[str, float] | None


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def answer_table(answers: Sequence[Answer], options: Sequence[str]) -> np.ndarray:
    index = {o: k for k, o in enumerate(options)}
    table = np.zeros((len(answers), len(options)), np.float32)
    for row, answer in zip(table, answers):
        if answer is None:
            continue
        for option, p in ({answer: 1.0} if isinstance(answer, str) else answer).items():
            if option not in index:
                raise ValueError(f"unknown option {option!r}")
            row[index[option]] = p
        if not row.sum() > 0:
            raise ValueError("the probabilities of an answer must have a positive sum")
        row /= row.sum()
    return table


def _write(networks, names, vectors, table, source) -> list[tuple[np.ndarray, np.ndarray]]:
    n = READ_BY_NETWORK
    tensors = [
        torch.from_numpy(np.ascontiguousarray(x, np.float32))
        for x in (names, vectors[:n], table[:n], source[:n])
    ]
    return [tuple(x.numpy() for x in net.write(*tensors)) for net in networks]


def _soft_labels(networks, spaces, table, source) -> np.ndarray:
    rows = []
    for names, vectors in spaces:
        for keys, bias in _write(networks, names, vectors, table, source):
            rows.append(log_softmax(vectors @ keys.T + bias))
    return np.mean(rows, 0)


def _pad(names: np.ndarray, width: int) -> np.ndarray:
    return np.concatenate([names, np.zeros((len(names), width - names.shape[1]), np.float32)], 1)


def reader_space(vectors: np.ndarray) -> np.ndarray:
    with np.load(WEIGHTS / "reader_layers.npz") as z:
        layers = z["gain"] * (vectors[:, EMBEDDING:] - z["mean"]) / z["std"]
    scale = (1 + LAYER_SHARE**2) ** -0.5
    return (scale * np.concatenate([vectors[:, :EMBEDDING], layers], 1)).astype(np.float32)


def lower(table: np.ndarray, names: np.ndarray, vectors: np.ndarray, ridge: float = RIDGE):
    final, layers = vectors[:, :EMBEDDING], vectors[:, EMBEDDING:]
    mean, std = layers.mean(0), layers.std(0) + 1e-4
    z = (layers - mean) / std
    gain = LAYER_SHARE / max(np.linalg.norm(z, axis=1).mean(), 1e-6)
    x = np.concatenate([final, gain * z], 1)
    keys = SCALE * exact_fit(x, table, _pad(names, x.shape[1]), ridge)
    layer_keys = gain * keys[:, EMBEDDING:] / std
    return np.concatenate([keys[:, :EMBEDDING], layer_keys], 1), -layer_keys @ mean


class Compiler:
    def __init__(
        self,
        reader: Reader | None = None,
        networks: Sequence[CompilerNetwork] | None = None,
        device: str | None = None,
        log: Callable[[str], None] = lambda message: None,
    ):
        self.device, self.log = device, log
        self._reader = reader
        self._embedders: dict[str, Embedder] = {}
        self._networks = networks
        self._last: tuple[list[str], np.ndarray] | None = None

    @property
    def reader(self) -> Reader:
        self._reader = self._reader or Reader()
        return self._reader

    @property
    def networks(self) -> Sequence[CompilerNetwork]:
        self._networks = self._networks or network.pretrained()
        return self._networks

    def embedder(self, name: str) -> Embedder:
        if name not in self._embedders:
            self._embedders[name] = Embedder(name, self.device)
        return self._embedders[name]

    def compile(
        self,
        question: str,
        options: Sequence[str],
        texts: Sequence[str] = (),
        answers: Sequence[Answer] | None = None,
        labels: Sequence[Answer] | None = None,
        teacher: Teacher | None = None,
    ) -> Program:
        options = list(options)
        if len(options) < 2 or len(set(options)) != len(options):
            raise ValueError("a question needs at least two different options")
        start = time.time()
        texts, table, source = self._gather(texts, options, answers, labels)
        if not texts:
            self.log("no texts: the program is written from the names alone")
            names = self.embedder("mxbai").options(options)
            keys = SCALE * _pad(names, self.reader.width)
            return Program(question, options, keys, np.zeros(len(options)), {"texts": 0})
        if teacher is not None:
            self.log(f"asking the language model about some of the {len(texts)} texts")
            asked = self.ask(teacher, question, options, texts)
            use = np.flatnonzero(source[: len(asked)] == NONE)
            table[use], source[use] = asked[use], MODEL
        self.log(f"embedding {len(texts)} texts with three models and writing the program")
        keys, bias = self.write(options, texts, table, source)
        info = {
            "texts": len(texts),
            "answers": int((source == MODEL).sum()),
            "labels": int((source == PERSON).sum()),
            "seconds": round(time.time() - start, 1),
        }
        return Program(question, options, keys, bias, info)

    def write(self, options, texts, table, source) -> tuple[np.ndarray, np.ndarray]:
        names = self.embedder("mxbai").options(options)
        large = self._embed_texts(texts)
        vectors = self.reader(texts)
        own = reader_space(vectors)
        qwen = self.embedder("qwen3")
        spaces = [
            (names, large),
            (_pad(names, own.shape[1]), own),
            (qwen.options(options), qwen.texts(texts)),
        ]
        soft = softmax(_soft_labels(self.networks, spaces, table, source))
        return lower(soft, names, vectors)

    def _embed_texts(self, texts) -> np.ndarray:
        if self._last is None or self._last[0] != texts:
            self._last = list(texts), self.embedder("mxbai").texts(texts)
        return self._last[1]

    @staticmethod
    def _gather(texts, options, answers, labels):
        table = np.zeros((len(texts), len(options)), np.float32)
        source = np.zeros(len(texts), np.float32)
        for given, who in ((answers, MODEL), (labels, PERSON)):
            if given is None:
                continue
            if len(given) != len(texts):
                raise ValueError("answers and labels need one entry per text")
            rows = answer_table(given, options)
            has = rows.sum(1) > 0
            table[has], source[has] = rows[has], who
        best: dict[str, int] = {}
        for i, text in enumerate(texts):
            if text.strip() and (text not in best or source[i] > source[best[text]]):
                best[text] = i
        index = np.array(list(best.values()), int)
        if len(index) > READ_BY_NETWORK:
            index = index[np.argsort(-source[index], kind="stable")]
        return [texts[i] for i in index], table[index], source[index]

    def ask(self, teacher: Teacher, question: str, options, texts) -> np.ndarray:
        names, vectors = self.embedder("mxbai").options(options), self._embed_texts(texts)
        k = len(options)
        many = k > 24
        n = min(len(texts), int(np.clip(20 * k, 1000, 3000)))
        first = min(n, max(300, 2 * k))
        space, networks = [(names, vectors[:n])], self.networks
        nothing = np.zeros((n, k), np.float32), np.zeros(n, np.float32)
        shortlist = None
        if many:
            scores = _soft_labels(networks, space, *nothing)[:first]
            shortlist = np.argpartition(-scores, 20, 1)[:, :20]
        z = teacher.answer(texts[:first], question, options, shortlist=shortlist)
        table, source = nothing
        table[:first], source[:first] = softmax(z), MODEL
        scores = _soft_labels(networks, space, table, source)
        chosen = pick_examples(
            np.exp(scores[:first]), table[:first], texts[:first], 1 if many else 2
        )
        self.log(f"round 1: {first} answers, {len(chosen)} of them become examples")
        shortlist = np.argsort(-scores, 1)[:, :20] if many else None
        examples = [(texts[i], j) for i, j in chosen]
        z = teacher.answer(texts[:n], question, options, examples, shortlist, seed=1)
        self.log(f"round 2: {n} answers")
        return softmax(z)


def pick_examples(program, answers, texts, per_option: int, max_chars: int = 300):
    agreement = program * answers
    best = agreement.argmax(1)
    chosen = []
    for k in range(program.shape[1]):
        ranked = [int(i) for i in np.argsort(-agreement[:, k]) if best[i] == k]
        short = [i for i in ranked if len(texts[i]) <= max_chars]
        chosen += [(i, k) for i in (short or ranked)[:per_option]]
    return chosen


@dataclass
class VectorProgram:
    keys: np.ndarray
    bias: np.ndarray
    center: np.ndarray

    def __call__(self, vectors: np.ndarray) -> np.ndarray:
        return softmax(unit(vectors - self.center) @ self.keys.T + self.bias)


def compile_vectors(
    names: np.ndarray,
    items: np.ndarray,
    answers: np.ndarray | None = None,
    source: np.ndarray | None = None,
) -> VectorProgram:
    names, items = (np.asarray(x, np.float32) for x in (names, items))
    center = items.mean(0)
    table = np.zeros((len(items), len(names)), np.float32) if answers is None else answers
    source = (np.asarray(table).sum(1) > 0) * float(MODEL) if source is None else source
    programs = _write(
        network.pretrained(), unit(names - names.mean(0)), unit(items - center), table, source
    )
    keys, bias = (np.mean(x, 0) for x in zip(*programs))
    return VectorProgram(keys, bias, center)
