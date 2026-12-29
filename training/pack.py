from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oqd.compiler import reader_space
from oqd.embedders import Embedder
from oqd.reader import EMBEDDING, Reader
from oqd.solver import exact_fit

SKETCH = 512
PROBE = 40


def read_source(path: Path):
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]
    head, rows = lines[0], [r for r in lines[1:] if r["text"].strip()]
    rows = list({r["text"]: r for r in rows}.values())
    return head, rows


def macro_f1(predicted, gold) -> float:
    scores = []
    for c in np.unique(gold):
        hits = ((predicted == c) & (gold == c)).sum()
        scores.append(2 * hits / ((predicted == c).sum() + (gold == c).sum()))
    return float(np.mean(scores))


def learnable(V, gold, W, rng) -> float:
    i = rng.permutation(len(gold))[:800]
    V, (classes, gold) = V[i].astype(np.float32), np.unique(gold[i], return_inverse=True)
    W, k = W[classes].astype(np.float32), len(classes)
    train = np.zeros(len(gold), bool)
    for c in range(k):
        j = np.flatnonzero(gold == c)
        train[j[: (len(j) + 1) // 2]] = True
    if k < 2 or (~train).sum() < 4:
        return 0.05
    keys = exact_fit(V[train], np.eye(k, dtype=np.float32)[gold[train]], W, 0.03)
    score = macro_f1((V[~train] @ keys.T).argmax(1), gold[~train])
    above_chance = (score - 1 / k) / (1 - 1 / k)
    return 0.05 + 0.95 * float(np.clip((above_chance - 0.05) / 0.25, 0, 1))


def main():
    parser = argparse.ArgumentParser(description="Build a training pack from labeled texts")
    parser.add_argument("sources", help="folder with one .jsonl file per source")
    parser.add_argument("pack", help="folder to write")
    parser.add_argument(
        "--llm",
        nargs="?",
        const="",
        metavar="MODEL",
        help="let a language model answer some texts of every source",
    )
    parser.add_argument("--ask", type=int, default=300, help="texts per source for the model")
    args = parser.parse_args()
    pack, rng = Path(args.pack), np.random.default_rng(0)
    pack.mkdir(parents=True, exist_ok=True)

    text_id, option_id, index = {}, {}, {"size": [], "plain": [], "label": [], "text": []}
    tasks = []
    for path in sorted(Path(args.sources).glob("*.jsonl")):
        head, rows = read_source(path)
        options = sorted({r["label"] for r in rows})
        if len(options) < 2:
            print(f"{path.name}: skipped, fewer than two classes")
            continue
        names = np.array([option_id.setdefault(o, len(option_id)) for o in options])
        texts = np.array([text_id.setdefault(r["text"], len(text_id)) for r in rows])
        gold = np.array([options.index(r["label"]) for r in rows])
        index["size"].append(len(options))
        index["plain"].append(bool(head.get("uninformative")))
        index["label"].append(names)
        index["text"] += [texts[gold == k] for k in range(len(options))]
        few = rng.permutation(len(rows))[: args.ask]
        tasks.append((path.stem, head["question"], options, names, texts, gold, few))
        print(f"{path.name}: {len(options)} classes, {len(rows)} texts")
    all_texts, all_options = list(text_id), list(option_id)

    embedder = Embedder("mxbai")
    V, W = embedder.texts(all_texts), embedder.options(all_options)
    np.save(pack / "texts_mxbai.npy", V.astype(np.float16))
    np.save(pack / "options_mxbai.npy", W.astype(np.float16))
    reader, own = Reader(), []
    projection = rng.normal(size=(reader.width - EMBEDDING, SKETCH)).astype(np.float32)
    projection /= SKETCH**0.5
    for i in range(0, len(all_texts), 10000):
        x = reader_space(reader(all_texts[i : i + 10000]))
        x = np.concatenate([x[:, :EMBEDDING], x[:, EMBEDDING:] @ projection], 1)
        own.append(x.astype(np.float16))
    np.save(pack / "texts_reader.npy", np.concatenate(own))
    padding = np.zeros((len(W), SKETCH), np.float32)
    np.save(pack / "options_reader.npy", np.concatenate([W, padding], 1).astype(np.float16))

    def starts(lists):
        return np.cumsum([0] + [len(x) for x in lists])

    factor = []
    for _, _, _, names, texts, gold, _ in tasks:
        few = np.concatenate([np.flatnonzero(gold == k)[:PROBE] for k in range(len(names))])
        factor.append(learnable(V[texts[few]], gold[few], W[names], rng))
    np.savez(
        pack / "index.npz",
        size=index["size"],
        plain=index["plain"],
        label=np.concatenate(index["label"]),
        text=np.concatenate(index["text"]),
        text_at=starts(index["text"]),
        learnable=factor,
        task=[t[0] for t in tasks],
        task_opt=np.concatenate([t[3] for t in tasks]),
        task_opt_at=starts([t[3] for t in tasks]),
        task_text=np.concatenate([t[4][t[6]] for t in tasks]),
        task_text_at=starts([t[6] for t in tasks]),
        task_y=np.concatenate([t[5][t[6]] for t in tasks]),
        task_learnable=factor,
    )
    print(f"{len(tasks)} sources, {len(all_texts)} texts, {len(all_options)} options")

    if args.llm is None:
        return
    from oqd.teacher import MLXTeacher, TransformersTeacher

    teacher = TransformersTeacher(args.llm) if args.llm else MLXTeacher()
    (pack / "answers").mkdir(exist_ok=True)
    for name, question, options, names, texts, _, few in tasks:
        shortlist = None
        if len(options) > 24:
            shortlist = np.argpartition(-(V[texts[few]] @ W[names].T), 20, 1)[:, :20]
        z = teacher.answer(
            [all_texts[i] for i in texts[few]], question, options, shortlist=shortlist
        )
        np.save(pack / "answers" / f"{name}.npy", z.astype(np.float16))
        print(f"{name}: {len(few)} answers", flush=True)


if __name__ == "__main__":
    main()
