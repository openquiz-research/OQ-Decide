from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np

from oqd.cli import read_lines
from oqd.teacher import MLXTeacher, TransformersTeacher


def main():
    parser = argparse.ArgumentParser(description="Let a language model answer every text itself")
    parser.add_argument("question", help='JSON file: {"question": ..., "options": [...]}')
    parser.add_argument("texts", help="one text per line or .jsonl")
    parser.add_argument("--gold", help="file with the right answers, to report the accuracy")
    parser.add_argument("--llm", metavar="MODEL", help="a chat model of the Hugging Face hub")
    args = parser.parse_args()
    with open(args.question) as f:
        task = json.load(f)
    question, options = task["question"], task["options"]
    texts = read_lines(args.texts)
    gold = read_lines(args.gold) if args.gold else None
    teacher = TransformersTeacher(args.llm) if args.llm else MLXTeacher()
    teacher.answer(["warm up"], question, options)
    width, columns = max(map(len, options)), shutil.get_terminal_size((100, 30)).columns - 1
    start, hits = time.perf_counter(), 0
    for i, text in enumerate(texts):
        p = np.exp(teacher.answer([text], question, options, seed=i)[0])
        option = options[int(p.argmax())]
        hits += gold is not None and gold[i] == option
        print(f"{option:{width}s} {p.max():.2f}  {' '.join(text.split())}"[:columns], flush=True)
    seconds = time.perf_counter() - start
    accuracy = f", {100 * hits / len(texts):.1f}% right" if gold else ""
    print(f"{len(texts)} texts in {seconds:.1f} s, {len(texts) / seconds:.0f} per second{accuracy}")


if __name__ == "__main__":
    main()
