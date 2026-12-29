# Reproducing the paper

```sh
pip install -e ".[bench,onnx]"
```

Datasets and models are downloaded from the Hugging Face hub on first use. Every download is pinned to one revision, in [benchmarks/suites.py](../benchmarks/suites.py) and [src/oqd/models.py](../src/oqd/models.py).

## Accuracy

```sh
python benchmarks/run.py domain --evidence names            # O0: option names
python benchmarks/run.py domain --evidence texts            # O1: + unlabeled texts
python benchmarks/run.py domain --evidence llm              # O2: + answers of the 9B model
python benchmarks/run.py btzsc  --evidence llm --limit 100  # O2 with 100 answers per program
```

`btzsc` works the same way. The script prints its scores next to those of the paper. Restrict a run with `--tasks symptoms trec6`, save the scores with `--out scores.json`.

What to expect: means agree with the paper to about 0.1 points. Single small tasks can move by a few texts (about half a point on tasks with a few hundred texts), because embeddings computed on another device differ in their last digits.

**The answers of the language model** are stored in [benchmarks/answers](../benchmarks/answers) as log-probabilities, 1.9 million numbers for 72 programs, without any text of the datasets. A fingerprint makes sure that they belong to the texts at hand. To ask the model again (Apple silicon, several hours):

```sh
pip install -e ".[llm]"
python benchmarks/run.py domain --evidence llm --ask
```

## The protocol

- Sixteen tasks of the domain suite have a public training split. Up to 3,000 of its texts (30 per option if that is more) serve as unlabeled texts, without their labels and without any text that also occurs in the test split.
- The other six and all of BTZSC have none that could be used. There, a hash of the text divides the test texts into two halves. Each half serves the program that is scored on the other, so no program is scored on a text it has seen.
- Macro-F1 is the mean over all classes that occur in the truth or in the predictions, as in scikit-learn.

## Speed

```sh
oqd export reader.onnx
python benchmarks/latency.py reader.onnx
```

One text at a time, one CPU thread, tokenizer included. The paper reports a median of 2.0 ms over the 22 tasks on an Apple M5. Run it on an idle machine.

These are times under steady load. A single decision after a pause takes longer, about 10 ms on a laptop, because the processor first has to leave its idle state.

## Tables

```sh
python benchmarks/tables.py    # writes docs/results.md from benchmarks/results/
```

[benchmarks/results](../benchmarks/results) holds the scores per task of all systems in the main table of the paper.

## Tests

```sh
pip install -e ".[dev,onnx]"
pytest              # seconds, no downloads
pytest -m models    # end to end with the real models
```
