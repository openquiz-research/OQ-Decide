from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

WEIGHTS = Path(__file__).parent / "weights"


class Source(NamedTuple):
    repo: str
    revision: str
    files: tuple[str, ...]


SOURCES = {
    "reader": Source(
        "MongoDB/mdbr-leaf-mt",
        "1ed41b22ce166d66c24f88ebfc340e1f03adb20f",
        ("config.json", "tokenizer.json", "model.safetensors", "2_Dense/*"),
    ),
    "mxbai": Source(
        "mixedbread-ai/mxbai-embed-large-v1",
        "b33106f585b9ce46904ad7443a3b52b7a63e231c",
        ("*.json", "vocab.txt", "model.safetensors"),
    ),
    "qwen3": Source(
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        ("*.json", "merges.txt", "*.safetensors"),
    ),
    "teacher": Source(
        "mlx-community/Qwen3.5-9B-4bit",
        "8b2b98c00a6b4d291155e4890773ca8f769aee53",
        ("*.json", "*.jinja", "*.txt", "*.safetensors"),
    ),
}


def fetch(name: str) -> Path:
    source = SOURCES[name]
    if root := os.environ.get("OQD_MODELS"):
        local = Path(root) / source.repo.replace("/", "__")
        if local.is_dir():
            return local
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(source.repo, revision=source.revision, allow_patterns=list(source.files))
    )
