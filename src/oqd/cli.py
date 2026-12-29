from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .program import Program


def read_lines(path: str) -> list:
    lines = [x for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]
    return [json.loads(x) for x in lines] if path.endswith(".jsonl") else lines


def note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def compile_command(args) -> None:
    from .compiler import Compiler

    start = time.time()
    schema = json.loads(Path(args.question).read_text(encoding="utf-8"))
    if not isinstance(schema, dict) or not {"question", "options"} <= schema.keys():
        raise ValueError(f'{args.question} must look like {{"question": "...", "options": [...]}}')
    texts = read_lines(args.texts) if args.texts else []
    teacher = None
    if args.llm is not None:
        from .teacher import MLXTeacher, TransformersTeacher

        teacher = TransformersTeacher(args.llm) if args.llm else MLXTeacher()
    program = Compiler(
        device=args.device, log=lambda m: note(f"[{time.time() - start:5.1f} s] {m}")
    ).compile(
        schema["question"],
        schema["options"],
        texts,
        answers=read_lines(args.answers) if args.answers else None,
        labels=read_lines(args.labels) if args.labels else None,
        teacher=teacher,
    )
    program.save(args.out)
    size = Path(args.out).stat().st_size / 1000
    note(
        f"[{time.time() - start:5.1f} s] {args.out}: {len(program.options)} options, {size:.0f} KB"
    )


def run_command(args) -> None:
    program = Program.load(args.program)
    if args.onnx:
        from .reader import OnnxReader

        reader = OnnxReader(args.onnx, threads=args.threads)
    else:
        from .reader import Reader

        reader = Reader(threads=args.threads)
    for _ in range(3):
        reader(["warm up"])
    if args.texts is None and sys.stdin.isatty():
        return interactive(program, reader)

    texts = read_lines(args.texts) if args.texts else (x.rstrip("\n") for x in sys.stdin)
    gold = read_lines(args.gold) if args.gold else None
    table = sys.stdout.isatty() and not args.json
    width = max(map(len, program.options))
    columns = shutil.get_terminal_size((100, 30)).columns - 1
    start, count, hits = time.perf_counter(), 0, 0
    for text in texts:
        began = time.perf_counter()
        p = program(reader([text]))[0]
        ms = 1e3 * (time.perf_counter() - began)
        option = program.options[int(p.argmax())]
        hits += gold is not None and gold[count] == option
        count += 1
        if table:
            print(f"{option:{width}s} {p.max():.2f}  {' '.join(text.split())}"[:columns])
        else:
            ranked = {program.options[k]: round(float(p[k]), 4) for k in np.argsort(-p)}
            row = {"answer": option, "ms": round(ms, 2), "p": ranked}
            print(json.dumps(row, ensure_ascii=False), flush=True)
    seconds = time.perf_counter() - start
    if count:
        accuracy = f", {100 * hits / count:.1f}% right" if gold else ""
        note(f"{count} texts in {seconds:.1f} s, {count / seconds:.0f} per second{accuracy}")


def interactive(program: Program, reader) -> None:
    print(program.question)
    width = max(map(len, program.options))
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            return print()
        p = program(reader([text]))[0]
        for k in np.argsort(-p)[:3]:
            print(f"  {program.options[k]:{width}s} {p[k]:.2f}")


def info_command(args) -> None:
    program = Program.load(args.program)
    print(program.question)
    for option in program.options:
        print(f"  {option}")
    print(json.dumps(program.info))


def export_command(args) -> None:
    from .reader import export_onnx

    export_onnx(args.out)
    note(f"{args.out}: {Path(args.out).stat().st_size / 1e6:.0f} MB")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="oqd", description="Compile a question once, then decide on one CPU thread."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("compile", help="write the program of a question")
    p.add_argument("question", help='JSON file: {"question": ..., "options": [...]}')
    p.add_argument("texts", nargs="?", help="past inputs without labels, one per line or .jsonl")
    p.add_argument("-o", "--out", required=True, help="the program, for example tickets.npz")
    p.add_argument(
        "--llm",
        nargs="?",
        const="",
        metavar="MODEL",
        help="let a local language model answer a part of the texts first. Without a name: "
        "Qwen3.5-9B in 4 bits on Apple silicon. With a name: a chat model of the Hugging Face hub",
    )
    p.add_argument(
        "--answers",
        help=".jsonl file with one line per text: an option, option probabilities or null",
    )
    p.add_argument("--labels", help="as --answers, for answers of people")
    p.add_argument("--device", help="for the embedding models: cuda, mps or cpu")
    p.set_defaults(run=compile_command)

    p = commands.add_parser("run", help="decide; without a file: from stdin or interactively")
    p.add_argument("program")
    p.add_argument("texts", nargs="?")
    p.add_argument("--gold", help="file with the right answers, to report the accuracy")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    p.add_argument("--onnx", help="reader written by `oqd export`, for ONNX Runtime")
    p.add_argument("--threads", type=int, default=1)
    p.set_defaults(run=run_command)

    p = commands.add_parser("info", help="show a program")
    p.add_argument("program")
    p.set_defaults(run=info_command)

    p = commands.add_parser("export", help="write the reader as an ONNX file")
    p.add_argument("out")
    p.set_defaults(run=export_command)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError) as error:
        sys.exit(f"oqd: {error}")
