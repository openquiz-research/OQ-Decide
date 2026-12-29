from __future__ import annotations

import argparse
import math
import queue
import threading
import time

import torch
from data import FIRST, Mix, Tasks

from oqd.embedders import best_device
from oqd.network import CompilerNetwork
from oqd.solver import masked_log_softmax


def losses(programs, V_test, y_test, option_mask):
    real = (y_test >= 0).float()
    mask = option_mask[:, None].expand(*y_test.shape, -1)
    gold = y_test.clamp(min=0)[..., None]
    out = []
    for keys, bias in programs:
        z = V_test @ keys.transpose(1, 2) + bias[:, None]
        log_p = masked_log_softmax(z, mask)
        out.append(-(log_p.gather(2, gold)[..., 0] * real).sum() / real.sum())
    right = z.masked_fill(~mask, -1e9).argmax(2) == y_test
    return out, (right * real).sum() / real.sum()


def schedule(step: int, steps: int) -> float:
    return min(1, (step + 1) / 200) * (0.02 + 0.49 * (1 + math.cos(math.pi * step / steps)))


def main():
    parser = argparse.ArgumentParser(description="Train a compiler network on a pack of tasks")
    parser.add_argument("pack", help="folder written by pack.py")
    parser.add_argument("out", help="where to write the weights, as .safetensors")
    parser.add_argument("--first", action="store_true", help="the first network of the paper")
    parser.add_argument("--spaces", nargs="+", default=["mxbai", "reader"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=best_device())
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tasks = Tasks(args.pack, args.spaces, FIRST if args.first else Mix(), args.seed)
    print(f"{len(tasks.sources)} sources, {len(tasks.labeled)} labeled tasks")
    network = CompilerNetwork(human=not args.first).to(args.device)
    print(f"{sum(p.numel() for p in network.parameters()):,} parameters")
    decay = [p for p in network.parameters() if p.ndim > 1]
    rest = [p for p in network.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.99),
        eps=1e-7,
    )

    batches = queue.Queue(32)

    def sample():
        for _ in range(args.steps):
            batches.put(tasks.batch(args.batch))

    threading.Thread(target=sample, daemon=True).start()
    start, history = time.time(), []
    for step in range(args.steps):
        *task, V_test, y_test = (torch.from_numpy(x).to(args.device) for x in batches.get())
        programs = network(*task)
        each, accuracy = losses(programs, V_test, y_test, task[3])
        loss = each[-1] + 0.2 * sum(each[1:-1]) / max(1, len(each) - 2)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * schedule(step, args.steps)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        history.append((each[0].item(), each[-1].item(), accuracy.item()))
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            first, last, acc = (sum(x) / len(history) for x in zip(*history))
            print(
                f"step {step + 1:5d}  loss of the hand-designed fit {first:.3f}  "
                f"of the network {last:.3f}  accuracy {acc:.3f}  "
                f"{(time.time() - start) / 60:.1f} min",
                flush=True,
            )
            history = []
            network.save(args.out)


if __name__ == "__main__":
    main()
