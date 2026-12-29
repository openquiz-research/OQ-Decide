from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .models import WEIGHTS
from .solver import SCALE, hand_designed_fit, masked_log_softmax, refit_biases, ridge_fit

NONE, MODEL, PERSON = 0, 1, 2
HUMAN_WEIGHT = 4.0
_LOW = -1e9


class CompilerNetwork(nn.Module):
    def __init__(self, width: int = 64, layers: int = 4, human: bool = True):
        super().__init__()
        self.width, self.human = width, human
        c, features = width, 23 if human else 17

        def stack(inputs: int, outputs: int, zero: bool = False) -> nn.ModuleList:
            linear = nn.ModuleList(nn.Linear(inputs, outputs) for _ in range(layers))
            if zero:
                for module in linear:
                    nn.init.zeros_(module.weight)
                    nn.init.zeros_(module.bias)
            return linear

        self.input = stack(features, c)
        self.mix = stack(6 * c, 2 * c)
        self.output = stack(2 * c, c)
        self.norm = nn.ModuleList(nn.LayerNorm(c) for _ in range(layers))
        self.attention = stack(c, 2)
        self.gate = stack(2 * c, 5, zero=True)
        self.temperature = stack(2 * c, 1, zero=True)
        if human:
            self.choice = stack(2 * c, 1, zero=True)
        self.neighbor_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.fade = nn.Parameter(torch.zeros(layers))

    def forward(self, V, W0, text_mask, option_mask, Y, source):
        mask = text_mask[..., None] & option_mask[:, None]
        cell = mask[..., None]
        n = text_mask.sum(1).clamp(min=1)[:, None, None].float()
        k = option_mask.sum(1).clamp(min=1)[:, None, None].float()
        mean = (V * text_mask[..., None]).sum(1, keepdim=True) / n
        answered = source.clamp(max=1.0) * text_mask
        checked = (source > 1.5) * text_mask if self.human else torch.zeros_like(answered)
        weight = answered * (1.0 + (HUMAN_WEIGHT - 1.0) * checked)
        count, count_human = (x.sum(1)[:, None, None] for x in (answered, checked))

        def everywhere(x):
            return x.expand(mask.shape)

        def centered(z):
            return z - (z * mask).sum(2, keepdim=True) / k

        def scores(program):
            return V @ program[0].transpose(1, 2) + program[1]

        with torch.no_grad():
            keys, bias = hand_designed_fit(V, W0, text_mask, option_mask, Y, weight)
            starts = [(SCALE * keys, bias)]
            if self.human:
                keys, bias = ridge_fit(V, W0, option_mask, Y, weight, ridge=0.01)
                starts.append((SCALE * keys, bias))
                starts = [
                    (A, b + refit_biases(scores((A, b)), checked, Y, mask)) for A, b in starts
                ]
        A, b = starts[0]
        programs = [(A, b[:, 0])]

        similarity = self.neighbor_scale.exp() * (V @ V.transpose(1, 2))
        similarity = similarity - 1e4 * torch.eye(V.shape[1], device=V.device)

        def neighbor_vote(P, weight):
            near = similarity.masked_fill(~(weight > 0)[:, None], _LOW).softmax(2)
            return near @ (P * weight[..., None]) * (weight.sum(1)[:, None, None] > 1)

        def share_of(weight, count):
            shares = (Y * weight[..., None] * mask).sum(1, keepdim=True) / count.clamp(min=1.0)
            return everywhere((shares * k + 1e-2).log() / 3.0 * (count > 0))

        has_answer = everywhere(answered[..., None])
        first = centered(scores(starts[0]))
        votes = neighbor_vote(Y, answered)
        agreement = ((votes * Y * mask).sum(2) * answered).sum(1)[:, None, None]
        fixed = [
            Y * has_answer,
            has_answer,
            everywhere(k.log() / 4.0),
            first / 5.0,
            masked_log_softmax(first, mask).exp() * mask,
            share_of(answered, count),
            everywhere(count.log1p() / 6.0),
            centered(SCALE * (V @ W0.transpose(1, 2))) / 5.0,
            votes,
        ]
        reliability = everywhere(agreement / count.clamp(min=1.0))
        extra = []
        if self.human:
            second = centered(scores(starts[1]))
            extra = [
                everywhere(checked[..., None]),
                everywhere((count_human / k).log1p() / 3.0),
                second / 5.0,
                masked_log_softmax(second, mask).exp() * mask,
                share_of(checked, count_human),
            ]

        hidden = V.new_zeros(*mask.shape, self.width)
        for layer in range(len(self.input)):
            z = scores((A, b))
            mu = (z * mask).sum(1, keepdim=True) / n
            spread = ((z - mu).square() * mask).sum(1, keepdim=True) / n
            log_p = masked_log_softmax(z, mask)
            p = log_p.exp() * mask
            best = z.masked_fill(~mask, _LOW).amax(2, keepdim=True)
            share = p.sum(1, keepdim=True) / n * k
            features = [
                centered(z) / 5.0,
                (z - mu) / (spread + 1e-2).sqrt(),
                log_p.clamp(min=-12.0) / 4.0,
                p,
                (z - best).clamp(min=-30.0) / 5.0,
                everywhere((share + 1e-3).log()),
                *fixed,
                neighbor_vote(p, text_mask.float()),
                reliability,
                *extra,
            ]
            if self.human:
                difference = ((Y - p) * checked[..., None]).sum(1, keepdim=True)
                features.append(everywhere(difference / (count_human + 4.0) * k))

            x = hidden + F.gelu(self.input[layer](torch.stack(features, -1) * cell)) * cell
            w = p[..., None]
            high = x.masked_fill(~cell, -1e4)
            column = torch.cat(
                [
                    x.sum(1, keepdim=True) / n[..., None],
                    (x * w).sum(1, keepdim=True) / (w.sum(1, keepdim=True) + 1e-3),
                ],
                -1,
            )
            row = torch.cat([x.sum(2, keepdim=True) / k[..., None], high.amax(2, keepdim=True)], -1)
            shape = (*x.shape[:3], 2 * self.width)
            mixed = torch.cat([x, x * w, column.expand(shape), row.expand(shape)], -1)
            hidden = hidden + self.output[layer](F.gelu(self.mix[layer](mixed))) * cell
            hidden = self.norm[layer](hidden) * cell

            attention = self.attention[layer](hidden).masked_fill(~cell, _LOW).softmax(1) * cell
            pooled = torch.cat([hidden.sum(1) / n, hidden.masked_fill(~cell, -1e4).amax(1)], -1)
            pooled = pooled * option_mask[..., None]
            if self.human:
                move = self.choice[layer](pooled) * option_mask[..., None]
                A = A + move * (starts[1][0] - A)
                b = b + move.transpose(1, 2) * (starts[1][1] - b)
            fade = (1.0 + count / k / 8.0) ** -F.softplus(self.fade[layer])
            g = 5.0 * fade * self.gate[layer](pooled) * option_mask[..., None]
            toward, away = (attention[..., i].transpose(1, 2) @ V - mean for i in (0, 1))
            delta = g[..., :1] * toward + g[..., 1:2] * away + g[..., 2:3] * W0
            delta = delta + 0.2 * g[..., 3:4] * A
            pooled_task = pooled.sum(1, keepdim=True) / k
            heat = (fade * self.temperature[layer](pooled_task)).exp()
            shift = (g[..., 4:] - delta @ mean.transpose(1, 2)).transpose(1, 2)
            A, b = heat * (A + delta), heat * (b + shift)
            programs.append((A, b[:, 0]))
        return programs

    @torch.inference_mode()
    def write(self, names, vectors, answers=None, source=None):
        n, k = len(vectors), len(names)
        answers = vectors.new_zeros(n, k) if answers is None else answers
        source = vectors.new_zeros(n) if source is None else source
        text_mask = torch.ones(1, n, dtype=torch.bool, device=vectors.device)
        option_mask = torch.ones(1, k, dtype=torch.bool, device=vectors.device)
        A, b = self(
            vectors[None], names[None], text_mask, option_mask, answers[None], source[None]
        )[-1]
        return A[0], b[0]

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        config = {"width": self.width, "layers": len(self.input), "human": self.human}
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, path, metadata={"config": json.dumps(config)})

    @classmethod
    def load(cls, path: str | Path) -> CompilerNetwork:
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            network = cls(**json.loads(f.metadata()["config"]))
            names = f.keys()
            network.load_state_dict({name: f.get_tensor(name) for name in names})
        return network.eval()


def pretrained() -> list[CompilerNetwork]:
    return [CompilerNetwork.load(WEIGHTS / f"compiler_{i}.safetensors") for i in (1, 2)]
