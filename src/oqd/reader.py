from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .models import WEIGHTS, fetch

EMBEDDING = 1024
MAX_CHARS, HEAD, TAIL = 8000, 382, 127


class _Layer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.output = (nn.Linear(dim, dim) for _ in range(4))
        self.norm1 = nn.LayerNorm(dim, eps=1e-12)
        self.norm2 = nn.LayerNorm(dim, eps=1e-12)
        self.up, self.down = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = (
            f(x).view(batch, length, self.heads, dim // self.heads).transpose(1, 2)
            for f in (self.query, self.key, self.value)
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = self.norm1(x + self.output(y.transpose(1, 2).reshape(batch, length, dim)))
        return self.norm2(x + self.down(F.gelu(self.up(x))))


class ReaderNetwork(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        dim = config["hidden_size"]
        self.words = nn.Embedding(config["vocab_size"], dim)
        self.positions = nn.Embedding(config["max_position_embeddings"], dim)
        self.types = nn.Embedding(config["type_vocab_size"], dim)
        self.norm = nn.LayerNorm(dim, eps=1e-12)
        self.layers = nn.ModuleList(
            _Layer(dim, config["num_attention_heads"], config["intermediate_size"])
            for _ in range(config["num_hidden_layers"])
        )
        self.project = nn.Linear(dim, EMBEDDING)
        self.register_buffer("mean", torch.zeros(EMBEDDING))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        x = self.words(ids) + self.positions(torch.arange(length, device=ids.device))
        x = self.norm(x + self.types.weight[0])
        attention = mask[:, None, None].expand(-1, -1, length, -1)
        weight = mask[..., None].float()
        pooled = []
        for layer in self.layers:
            x = layer(x, attention)
            pooled.append((x * weight).sum(1) / weight.sum(1))
        final = F.normalize(self.project(pooled[-1]), dim=-1)
        return torch.cat([F.normalize(final - self.mean, dim=-1), *pooled], 1)


_NAMES = {
    "embeddings.word_embeddings.": "words.",
    "embeddings.position_embeddings.": "positions.",
    "embeddings.token_type_embeddings.": "types.",
    "embeddings.LayerNorm.": "norm.",
    "encoder.layer.": "layers.",
    ".attention.self.query.": ".query.",
    ".attention.self.key.": ".key.",
    ".attention.self.value.": ".value.",
    ".attention.output.dense.": ".output.",
    ".attention.output.LayerNorm.": ".norm1.",
    ".intermediate.dense.": ".up.",
    ".output.dense.": ".down.",
    ".output.LayerNorm.": ".norm2.",
}


def load_network(path: str | Path | None = None) -> ReaderNetwork:
    from safetensors.torch import load_file

    path = Path(path or fetch("reader"))
    network = ReaderNetwork(json.loads((path / "config.json").read_text()))
    state = {}
    for name, value in load_file(path / "model.safetensors").items():
        for old, new in _NAMES.items():
            name = name.replace(old, new)
        if not name.startswith("pooler") and "position_ids" not in name:
            state[name] = value.float()
    dense = load_file(path / "2_Dense" / "model.safetensors")
    state["project.weight"] = dense["linear.weight"].float()
    state["project.bias"] = dense.get("linear.bias", torch.zeros(EMBEDDING)).float()
    state["mean"] = torch.from_numpy(np.load(WEIGHTS / "mean_mxbai.npy")).float().reshape(-1)
    network.load_state_dict(state)
    return network.eval()


class _Batches:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.start, self.end = (self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]"))
        config = json.loads((path / "config.json").read_text())
        self.width = EMBEDDING + config["num_hidden_layers"] * config["hidden_size"]

    def _tokens(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text[:MAX_CHARS], add_special_tokens=False).ids
        if len(ids) > HEAD + TAIL + 1:
            ids = ids[:HEAD] + ids[-TAIL:]
        return [self.start, *ids, self.end]

    def _forward(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        rows = [self._tokens(t) for t in texts]
        order = np.argsort([len(r) for r in rows], kind="stable")
        out = np.zeros((len(rows), self.width), np.float32)
        for i in range(0, len(rows), batch_size):
            index = order[i : i + batch_size]
            length = max(len(rows[j]) for j in index)
            ids = np.zeros((len(index), length), np.int64)
            mask = np.zeros((len(index), length), bool)
            for n, j in enumerate(index):
                ids[n, : len(rows[j])] = rows[j]
                mask[n, : len(rows[j])] = True
            out[index] = self._forward(ids, mask)
        return out


class Reader(_Batches):
    def __init__(
        self, path: str | Path | None = None, device: str = "cpu", threads: int | None = None
    ):
        path = Path(path or fetch("reader"))
        super().__init__(path)
        if threads:
            torch.set_num_threads(threads)
        self.device = device
        self.network = load_network(path).to(device)

    @torch.inference_mode()
    def _forward(self, ids, mask):
        ids, mask = (torch.from_numpy(x).to(self.device) for x in (ids, mask))
        return self.network(ids, mask).float().cpu().numpy()


class OnnxReader(_Batches):
    def __init__(self, onnx: str | Path, path: str | Path | None = None, threads: int = 1):
        import onnxruntime

        super().__init__(Path(path or fetch("reader")))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        self.session = onnxruntime.InferenceSession(
            str(onnx), options, providers=["CPUExecutionProvider"]
        )

    def _forward(self, ids, mask):
        return self.session.run(None, {"ids": ids, "mask": mask})[0]


def export_onnx(out: str | Path, path: str | Path | None = None) -> None:
    network = load_network(path)
    ids, mask = torch.randint(1000, 25000, (2, 20)), torch.ones(2, 20, dtype=torch.bool)
    axes = {0: "batch", 1: "length"}
    torch.onnx.export(
        network,
        (ids, mask),
        str(out),
        input_names=["ids", "mask"],
        output_names=["vectors"],
        dynamic_axes={"ids": axes, "mask": axes, "vectors": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
