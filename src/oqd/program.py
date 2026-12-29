from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .reader import EMBEDDING


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


@dataclass
class Program:
    question: str
    options: list[str]
    keys: np.ndarray
    bias: np.ndarray
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.options = list(self.options)
        self.keys = np.asarray(self.keys, np.float32)
        self.bias = np.asarray(self.bias, np.float32)
        if not len(self.options) == len(self.keys) == len(self.bias):
            raise ValueError("a program needs one key and one bias for every option")

    def __call__(self, vectors: np.ndarray) -> np.ndarray:
        return softmax(vectors @ self.keys.T + self.bias)

    def decide(
        self, reader: Callable[[Sequence[str]], np.ndarray], texts: str | Sequence[str]
    ) -> list[tuple[str, float]]:
        p = self(reader([texts] if isinstance(texts, str) else texts))
        return [(self.options[k], float(row[k])) for row, k in zip(p, p.argmax(1))]

    def subset(self, options: Sequence[str]) -> Program:
        index = [self.options.index(o) for o in options]
        return Program(self.question, list(options), self.keys[index], self.bias[index], self.info)

    def save(self, path: str | Path) -> None:
        parts = self.keys[:, :EMBEDDING], self.keys[:, EMBEDDING:]
        scale = np.stack([np.abs(x).max(1, initial=0) / 127 + 1e-12 for x in parts], 1)
        scale = scale.astype(np.float32)
        keys = np.concatenate([np.rint(x / scale[:, [i]]) for i, x in enumerate(parts)], 1)
        meta = json.dumps({"question": self.question, "options": self.options, "info": self.info})
        with open(path, "wb") as f:
            np.savez(f, keys=keys.astype(np.int8), scale=scale, bias=self.bias, meta=meta)

    @classmethod
    def load(cls, path: str | Path) -> Program:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            keys, scale = z["keys"].astype(np.float32), z["scale"]
            bias = z["bias"]
        keys[:, :EMBEDDING] *= scale[:, :1]
        keys[:, EMBEDDING:] *= scale[:, 1:]
        return cls(meta["question"], meta["options"], keys, bias, meta["info"])
