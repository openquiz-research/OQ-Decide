from __future__ import annotations

from collections.abc import Sequence

import numpy as np

LETTERS = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"abcdefghijklmnopqrstuvwxyz"]
HIDDEN = -25.0
_MARK = "\u241f"


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit * 3 // 4] + " ... " + text[-limit // 4 :]


class Teacher:
    tokenizer = None
    max_chars = 1500

    def last_logits(self, prefix: list[int], rows: list[list[int]], ids: list[int]) -> np.ndarray:
        raise NotImplementedError

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def answer(
        self,
        texts: Sequence[str],
        question: str,
        options: Sequence[str],
        examples: Sequence[tuple[str, int]] = (),
        shortlist: np.ndarray | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        letters = [x for x in LETTERS if len(self._encode(x)) == 1]
        shown_options = len(options) if shortlist is None else shortlist.shape[1]
        if shown_options > len(letters):
            raise ValueError(f"at most {len(letters)} options can be shown at once")
        rng = np.random.default_rng(seed)
        shown = [
            rng.permutation(len(options) if shortlist is None else shortlist[i])
            for i in range(len(texts))
        ]
        head = ""
        if examples:
            limit = 160 if len(options) > 24 else 300
            head = "Some texts with their answers. A few of the answers may be wrong.\n\n"
            head += "".join(
                f"Text:\n{shorten(t, limit)}\nAnswer: {options[k]}\n\n" for t, k in examples
            )
            head += "Now a new text.\n\n"
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": head + _MARK}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        before, after = chat.split(_MARK)
        rows = []
        for text, order in zip(texts, shown):
            listed = "\n".join(f"{x}. {options[k]}" for x, k in zip(letters, order))
            rows.append(
                self._encode(
                    f"Text:\n{shorten(text, self.max_chars)}\n\n"
                    f"Question about the text: {question}\n{listed}\n\n"
                    f"Reply with the letter of the best answer only.{after}"
                )
            )
        ids = [self._encode(x)[0] for x in letters[:shown_options]]
        logits = self.last_logits(self._encode(before), rows, ids)
        out = np.full((len(texts), len(options)), HIDDEN, np.float32)
        for i, order in enumerate(shown):
            z = logits[i, : len(order)]
            out[i, order] = z - np.logaddexp.reduce(z)
        return out


def _batches(rows: list[list[int]], prefix: int, tokens: int):
    order = np.argsort([-len(r) for r in rows], kind="stable")
    i = 0
    while i < len(order):
        length = -(-len(rows[order[i]]) // 16) * 16
        index = order[i : i + max(1, min(48, tokens // (length + prefix // 4)))]
        i += len(index)
        ids = np.zeros((len(index), length), np.int64)
        for n, j in enumerate(index):
            ids[n, : len(rows[j])] = rows[j]
        yield index, ids, np.array([len(rows[j]) for j in index])


class MLXTeacher(Teacher):
    def __init__(self, path: str | None = None):
        import mlx.core as mx
        from mlx_lm import load

        if path is None:
            from .models import fetch

            path = str(fetch("teacher"))
        self.mx = mx
        mx.set_cache_limit(2 << 30)
        self.model, self.tokenizer = load(path)
        self.core = getattr(self.model, "language_model", self.model)

    def last_logits(self, prefix, rows, ids):
        from mlx_lm.models.cache import make_prompt_cache

        mx, out = self.mx, np.zeros((len(rows), len(ids)), np.float32)
        cache = make_prompt_cache(self.model)
        self.core.model(mx.array([prefix]), cache=cache)
        mx.eval([c.state for c in cache])
        states = [c.state for c in cache]

        def repeat(x, n):
            if x is None or isinstance(x, int):
                return x
            if isinstance(x, (list, tuple)):
                return type(x)(repeat(y, n) for y in x)
            return mx.broadcast_to(x, (n, *x.shape[1:]))

        for index, tokens, size in _batches(rows, len(prefix), 16000):
            batch_cache = make_prompt_cache(self.model)
            for c, state in zip(batch_cache, states):
                c.state = repeat(state, len(index))
            hidden = self.core.model(mx.array(tokens.astype(np.int32)), cache=batch_cache)
            hidden = hidden[mx.arange(len(index)), mx.array(size - 1)]
            if "lm_head" in self.core:
                logits = self.core.lm_head(hidden)
            else:
                logits = self.core.model.embed_tokens.as_linear(hidden)
            out[index] = np.array(logits[:, mx.array(ids)].astype(mx.float32))
        return out


class TransformersTeacher(Teacher):
    def __init__(self, model: str, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .embedders import best_device

        self.device = device or best_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
        self.model = self.model.to(self.device).eval()

    def last_logits(self, prefix, rows, ids):
        import copy

        import torch

        out = np.zeros((len(rows), len(ids)), np.float32)
        with torch.inference_mode():
            start = torch.tensor([prefix], device=self.device)
            cache = self.model.model(input_ids=start, use_cache=True).past_key_values
            for index, tokens, size in _batches(rows, len(prefix), 16000):
                batch_cache = copy.deepcopy(cache)
                batch_cache.batch_repeat_interleave(len(index))
                size = torch.from_numpy(size).to(self.device)
                tokens = torch.from_numpy(tokens).to(self.device)
                mask = torch.arange(tokens.shape[1], device=self.device)[None] < size[:, None]
                mask = torch.cat([mask.new_ones(len(index), len(prefix)), mask], 1)
                hidden = self.model.model(
                    input_ids=tokens, attention_mask=mask.long(), past_key_values=batch_cache
                ).last_hidden_state
                hidden = hidden[torch.arange(len(index), device=self.device), size - 1]
                out[index] = self.model.lm_head(hidden)[:, ids].float().cpu().numpy()
        return out
