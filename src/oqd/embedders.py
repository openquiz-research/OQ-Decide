from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .models import WEIGHTS, fetch

POOLING = {"mxbai": "first", "qwen3": "last"}
OPTION_TOKENS, TEXT_TOKENS = 64, 256


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


class Embedder:
    def __init__(self, name: str, device: str | None = None):
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging

        logging.disable_progress_bar()
        path = fetch(name)
        self.name, self.device = name, device or best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = AutoModel.from_pretrained(path, dtype=dtype).to(self.device).eval()
        self.mean = np.load(WEIGHTS / f"mean_{name}.npy").astype(np.float32).reshape(-1)

    def options(self, names: Sequence[str]) -> np.ndarray:
        return self._embed(names, OPTION_TOKENS)

    def texts(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([t[:4000] or " " for t in texts], TEXT_TOKENS)

    @torch.inference_mode()
    def _embed(self, texts, max_tokens: int, budget: int = 16384) -> np.ndarray:
        rows = self.tokenizer(list(texts), truncation=True, max_length=max_tokens)["input_ids"]
        order = np.argsort([-len(r) for r in rows], kind="stable")
        out = np.zeros((len(rows), self.model.config.hidden_size), np.float32)
        i = 0
        while i < len(order):
            length = -(-len(rows[order[i]]) // 8) * 8
            index = order[i : i + max(1, min(256, budget // length))]
            i += len(index)
            ids = np.full((len(index), length), self.tokenizer.pad_token_id or 0)
            size = np.array([len(rows[j]) for j in index])
            for n, j in enumerate(index):
                ids[n, : size[n]] = rows[j]
            ids, size = (torch.from_numpy(x).to(self.device) for x in (ids, size))
            mask = torch.arange(length, device=self.device)[None] < size[:, None]
            hidden = self.model(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            pick = size - 1 if POOLING[self.name] == "last" else torch.zeros_like(size)
            vectors = hidden[torch.arange(len(index), device=self.device), pick]
            out[index] = F.normalize(vectors.float(), dim=-1).cpu().numpy()
        return unit(out - self.mean)
