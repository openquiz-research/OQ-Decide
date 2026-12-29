from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from suites import fingerprint, parts, tasks

from oqd.compiler import Compiler
from oqd.network import MODEL, NONE
from oqd.program import Program, softmax

HERE = Path(__file__).parent


def macro_f1(predicted: np.ndarray, gold: np.ndarray) -> float:
    scores = []
    for c in np.union1d(predicted, gold):
        hits = ((predicted == c) & (gold == c)).sum()
        scores.append(2 * hits / ((predicted == c).sum() + (gold == c).sum()))
    return float(np.mean(scores))


def calibration_error(p: np.ndarray, gold: np.ndarray, bins: int = 15) -> float:
    confidence, right = p.max(1), p.argmax(1) == gold
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [
        abs(confidence[which == b].sum() - right[which == b].sum())
        for b in range(bins)
        if (which == b).any()
    ]
    return float(sum(gaps) / len(gold))


class StoredAnswers:
    def __init__(self, suite: str):
        self.file = np.load(HERE / "answers" / f"{suite}.npz")
        self.fingerprints = json.loads(str(self.file["fingerprints"]))

    def __call__(self, part) -> np.ndarray:
        answers = softmax(self.file[part.name].astype(np.float32))
        if fingerprint(part.unlabeled[: len(answers)]) != self.fingerprints[part.name]:
            raise ValueError(f"{part.name}: the texts differ from those that were answered")
        return answers


def choose(answers: int, limit: int | None) -> np.ndarray:
    if limit is None:
        return np.arange(answers)
    rng = np.random.default_rng(0)
    for size in (30, 100, 300):
        order = rng.permutation(answers)
        if size >= limit:
            break
    return order[:limit]


def compile_part(compiler, part, evidence, answers_of, limit) -> Program:
    if evidence == "names":
        return compiler.compile(part.question, part.options)
    n, k = len(part.unlabeled), len(part.options)
    table, source = np.zeros((n, k), np.float32), np.full(n, float(NONE), np.float32)
    if evidence == "llm":
        answers = answers_of(part)
        use = choose(len(answers), limit)
        table[use], source[use] = answers[use], MODEL
    keys, bias = compiler.write(part.options, part.unlabeled, table, source)
    return Program(part.question, part.options, keys, bias)


def main():
    parser = argparse.ArgumentParser(description="Compile and score all programs of a suite")
    parser.add_argument("suite", choices=["domain", "btzsc"])
    parser.add_argument(
        "--evidence",
        choices=["names", "texts", "llm"],
        default="llm",
        help="option names, also unlabeled texts, or also answers of the 9B model",
    )
    parser.add_argument("--tasks", nargs="+", help="only these tasks")
    parser.add_argument("--limit", type=int, help="use only so many answers per program")
    parser.add_argument("--ask", action="store_true", help="ask the language model again")
    parser.add_argument("--out", help="where to write the scores, as JSON")
    args = parser.parse_args()

    compiler = Compiler()
    answers_of = None
    if args.evidence == "llm" and args.ask:
        from oqd.teacher import MLXTeacher

        teacher = MLXTeacher()

        def answers_of(part):
            return compiler.ask(teacher, part.question, part.options, part.unlabeled)

    elif args.evidence == "llm":
        answers_of = StoredAnswers(args.suite)
    level = args.evidence + (f"_{args.limit}" if args.evidence == "llm" and args.limit else "")
    published = HERE / "results" / args.suite / f"compiled_{level}.json"
    published = json.loads(published.read_text()) if published.exists() else {}

    results = {}
    print(f"{'':27s}   K      n   acc.    F1    paper          seconds")
    for name in args.tasks or tasks(args.suite):
        start, p, gold = time.time(), [], []
        for part in parts(args.suite, name):
            program = compile_part(compiler, part, args.evidence, answers_of, args.limit)
            p.append(program(compiler.reader(part.texts)))
            gold += part.gold
        p, gold = np.concatenate(p), np.array(gold)
        row = {
            "n": len(gold),
            "K": p.shape[1],
            "acc": float((p.argmax(1) == gold).mean()),
            "f1": macro_f1(p.argmax(1), gold),
            "ece": calibration_error(p, gold),
        }
        results[name] = row
        paper = published.get(name)
        paper = f"{100 * paper['acc']:5.1f} {100 * paper['f1']:5.1f}" if paper else " " * 11
        print(
            f"{name:27s} {row['K']:3d} {row['n']:6d}  {100 * row['acc']:5.1f} "
            f"{100 * row['f1']:5.1f}    {paper}    {time.time() - start:6.1f}",
            flush=True,
        )
    mean = {m: float(np.mean([r[m] for r in results.values()])) for m in ("acc", "f1", "ece")}
    print(f"{'mean':39s}  {100 * mean['acc']:5.1f} {100 * mean['f1']:5.1f}")
    if args.out:
        Path(args.out).write_text(json.dumps({**results, "mean": mean}, indent=1))


if __name__ == "__main__":
    main()
