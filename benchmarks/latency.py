from __future__ import annotations

import argparse
import time

import numpy as np
from suites import parts, tasks

from oqd import OnnxReader
from oqd.program import softmax


def main():
    parser = argparse.ArgumentParser(
        description="Time per decision on one CPU thread, one text at a time"
    )
    parser.add_argument("onnx", help="the file written by `oqd export`")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--texts", type=int, default=48, help="texts per task")
    args = parser.parse_args()
    reader, rng = OnnxReader(args.onnx, threads=args.threads), np.random.default_rng(0)
    means = []
    print(f"{'':20s} options  words      ms")
    for name in tasks("domain"):
        part = parts("domain", name)[0]
        keys = rng.normal(size=(len(part.options), reader.width)).astype(np.float32)
        texts = [part.texts[i] for i in rng.permutation(len(part.texts))[: args.texts]]
        for text in texts[:5]:
            reader([text])
        times = []
        for text in texts:
            repeats = []
            for _ in range(3):
                start = time.perf_counter()
                softmax(reader([text]) @ keys.T)
                repeats.append(1e3 * (time.perf_counter() - start))
            times.append(np.median(repeats))
        means.append(np.mean(times))
        words = np.median([len(t.split()) for t in texts])
        print(f"{name:20s} {len(part.options):7d} {words:6.0f}  {means[-1]:6.2f}", flush=True)
    print(f"median over the tasks: {np.median(means):.2f} ms")


if __name__ == "__main__":
    main()
