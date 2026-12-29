<div align="center">

<a href="https://openquiz.ai"><img src="assets/logo.png" width="128" alt="OQ-Decide, by OpenQuiz"></a>

# OQ-Decide

### Compile the Question, Not the State

**A learned compiler that turns a question with fixed answers into a tiny program.<br>About 2 ms per decision on one CPU thread. No labels needed.**

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/paper-PDF-2a78d6)](paper/compile_the_question.pdf)
[![License](https://img.shields.io/badge/license-Apache_2.0-2a78d6)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-2a78d6)](pyproject.toml)

Hieu Phan

[OpenQuiz](https://openquiz.ai)

[Paper](paper/compile_the_question.pdf) · [Results](docs/results.md) · [Python API](docs/api.md) · [Model card](MODEL_CARD.md) · [Reproduce](docs/reproduce.md) · [Train](docs/training.md)

</div>

![A robot arm fetches the flashlight, the teddy bear, the mug and the scissors that a person asks for indirectly. Then a terminal: a question is compiled, and answers 311 calls in 0.5 seconds while a 9B language model needs 58.6 seconds. Last, a guard in a game reacts to a greeting, a purchase and a threat.](assets/demo.webp)

<sub>All answers and times are real output of this repository on an Apple M5 laptop. The robot arm and the game are simulated. Waiting is cut, and the language model runs 10 times faster on screen after the first 6 seconds.</sub>

Many applications ask the same question about every input. Which team gets this ticket? What does the caller want? Is this comment toxic? Large models answer well and pay the full price every time. Small classifiers are cheap and need labeled data for every question.

`oqd` compiles the question once. A small network, trained on hundreds of other tasks, reads the names of the options and some of your past inputs, without labels, and writes a program: one vector and one bias per option. From then on one frozen 23M-parameter encoder reads each input, whether the question has 2 options or 150.

![How it works: option names, past inputs and optional answers go into the learned compiler, which writes a program once. Every input then takes one pass of the reader and one dot product per option.](assets/overview.png)

## Highlights

- **As accurate as the model that taught it.** With answers of a 9B language model at compile time, programs reach 77.3% accuracy on 39,706 texts from 44 public tasks. The 9B model itself reaches 77.4%.
- **84 times faster.** 2.0 ms on one CPU thread against 197 ms for the 9B model on the GPU of the same laptop (medians over 22 tasks; 17 to 162 times, depending on the task).
- **No labels.** Option names and unlabeled texts are enough to start. Answers of a language model or of people help if you have them, and they may be wrong.
- **One compiler for every embedding space.** The network sees vectors only through their inner products. Trained on text alone, it also writes classifiers for images and sounds.
- **Small.** The compiler has 480k parameters. A program with 14 options is a file of 49 KB.

![Mean macro-F1 on the 22 datasets of BTZSC: compiled programs with 23M parameters reach 73.0 with answers of a 9B model and 66.7 without, Qwen3-Reranker-8B 72.2, Mistral-Nemo 67.0, Qwen3-8B 66.5.](assets/results.png)

<sub>A selection of the published scores on the [BTZSC leaderboard](https://huggingface.co/datasets/btzsc/btzsc-results), except BGE-small and MiniLM (our runs). Leaderboard models see the option names. Compiled programs also see unlabeled texts of the task, never the ones they are scored on. The lead over Qwen3-Reranker-8B is within the spread across datasets.</sub>

## Quick start

```sh
git clone https://github.com/openquiz-research/OQ-Decide.git
cd OQ-Decide
pip install -e .
```

Compile 14 kinds of calls to a bank from the names of the options and 252 past calls without labels. Then decide on 311 new calls:

```sh
oqd compile examples/bank.json examples/bank_calls.txt -o bank.npz
oqd run bank.npz examples/bank_new.txt --gold examples/bank_gold.txt
```

```
311 texts in 0.9 s, 344 per second, 96.1% right
```

The first command downloads three open models (about 2 GB) and then takes about 8 seconds on an Apple M5 laptop. The second one needs only the program and the 90 MB reader, and works on one CPU thread. Type your own sentences with `oqd run bank.npz`.

### Your own question

A question is a small JSON file, past inputs are a text file with one input per line (or `.jsonl` with one JSON string per line):

```json
{
  "question": "Which team should handle this ticket?",
  "options": ["billing", "bug", "account access", "feature request"]
}
```

```sh
oqd compile tickets.json past_tickets.txt -o tickets.npz
oqd run tickets.npz < new_tickets.txt > answers.jsonl
```

### More accuracy, still without labels

Let a language model on your own machine read a sample of the inputs while compiling. It is never called again. The bank example takes about two minutes this way.

```sh
# Qwen3.5-9B in 4 bits, the setup of the paper (Apple silicon, 6 GB)
pip install -e ".[llm]"
oqd compile tickets.json past_tickets.txt -o tickets.npz --llm

# another chat model from the Hugging Face hub, on any machine
oqd compile tickets.json past_tickets.txt -o tickets.npz --llm Qwen/Qwen3-4B
```

If you already have answers, pass them with `--answers`. If people have checked some decisions, pass those with `--labels`. Both are `.jsonl` files with one line per text: the name of an option, a probability for every option, or `null`.

### Python

```python
from oqd import Compiler, Program, Reader

program = Compiler().compile(
    "Which team should handle this ticket?",
    ["billing", "bug", "account access", "feature request"],
    texts=past_tickets,
)
program.save("tickets.npz")

reader = Reader(threads=1)  # one reader serves every program
program = Program.load("tickets.npz")
program.decide(reader, "I was charged twice this month")  # [(option, probability)]
program.subset(["billing", "bug"])  # drop or reorder options without compiling again
```

All arguments are described in the [API reference](docs/api.md).

For the speed of the paper, run the reader in ONNX Runtime (about 600 texts per second in the bank example):

```sh
pip install -e ".[onnx]"
oqd export reader.onnx
oqd run bank.npz examples/bank_new.txt --onnx reader.onnx
```

### Images, sounds and other embedding models

`compile_vectors` takes embeddings from any model and returns a classifier for that space:

```python
from oqd import compile_vectors

classify = compile_vectors(class_name_embeddings, unlabeled_image_embeddings)
probabilities = classify(new_image_embeddings)
```

On CLIP embeddings this raises the mean accuracy over seven image sets from 59.5% to 65.5%, and on CLAP embeddings it adds 6.9 points on sounds, with a network that has never seen an image or a sound. [examples/other_spaces.py](examples/other_spaces.py) shows the same for a text model that the compiler has not met.

## Results

Means over the tasks of each suite, accuracy / macro-F1 in percent. Compiled programs use no human label. In the row with 100 answers, up to 300 more answers of a first round only served to choose the examples in the prompt.

| System | Reads each input with | 22 public tasks | BTZSC |
|---|---|---|---|
| MiniLM-L6, cosine with the names | 22M | 54.2 / 50.3 | 53.6 / 50.7 |
| BGE-small, cosine with the names | 33M | 56.0 / 52.3 | 58.0 / 55.5 |
| Crivo-32M | 32M | 63.7 / 58.1 | 62.1 / 58.8 |
| Qwen3-Reranker-8B (leaderboard) | 8B | | 76.5 / 72.2 |
| **Compiled: names and unlabeled texts** | **23M** | **66.2 / 62.9** | **69.5 / 66.7** |
| **Compiled: + 100 answers of a 9B model** | **23M** | **74.5 / 69.6** | **75.8 / 71.7** |
| **Compiled: + all answers of a 9B model** | **23M** | **77.3 / 73.1** | **76.8 / 73.0** |

All baselines, calibration errors and scores per task are in [docs/results.md](docs/results.md). The answers of the language model are part of this repository, so the scores of the compiled programs can be [recomputed](docs/reproduce.md) without running one.

## How it works

1. **Look.** Two open embedding models and the reader embed the option names and the unlabeled texts.
2. **Write.** The learned compiler writes a program in each of these three spaces. It starts from a hand-designed fit and corrects it with what it has learned on 712 other tasks: which names mislead, which options overlap, and how language models err.
3. **Lower.** The programs label the texts, and a convex fit turns these soft labels into keys for the small reader.
4. **Run.** One pass of the reader, one dot product per option, one softmax.

With `--llm`, the language model works in two rounds. After the first, the compiler picks the examples on which program and language model agree most, and these examples go into the prompt of the second.

| Path | Content |
|---|---|
| [src/oqd](src/oqd) | the package: reader, compiler network, solver, command line, weights |
| [benchmarks](benchmarks) | the 44 test tasks, stored answers of the language model, scores, latency |
| [training](training) | task sampler, pack builder and training loop of the compiler |
| [examples](examples) | the bank example, a language model on the same calls for comparison, other embedding spaces |
| [docs](docs) | Python API, all results, reproduction, training |
| [tests](tests) | symmetries of the network, optimality of the solver, end-to-end runs |

## Good to know

- The reader sees at most 510 tokens. Of longer texts it keeps the first 382 and the last 127, and it reads no further than 8,000 characters.
- A program answers one question. A new question or a new option takes a new compilation, which is a matter of seconds.
- The paper evaluates English tasks.
- Texts at compile time should look like the inputs you expect later. A few hundred are a good start.

## Citation

```bibtex
@article{phan2026compile,
  title  = {Compile the Question, Not the State: A Learned Compiler for Tiny Decision Models},
  author = {Phan, Hieu},
  year   = {2026},
  note   = {Preprint}
}
```

Questions about the paper: Hieu Phan, [hieuphan@openquiz.ai](mailto:hieuphan@openquiz.ai). Questions about the code: please open an issue.

## About OpenQuiz

[OpenQuiz](https://openquiz.ai) is a platform for learning languages with flashcards, dictation, quizzes, spaced repetition and speaking practice in more than 50 languages. OQ-Decide is part of its research.

## License

Code and compiler weights are released under the [Apache License 2.0](LICENSE). The reader, both embedding models and the language model are open models under Apache 2.0 as well and are downloaded from their authors. The weights were trained on public collections, some of which are limited to research use; see the [model card](MODEL_CARD.md) before you use them in a product. The example calls come from [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14) (PolyAI, CC BY 4.0).
