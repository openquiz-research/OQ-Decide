# Python API

```python
from oqd import Compiler, OnnxReader, Program, Reader, compile_vectors
```

## Compiler

```python
Compiler(reader=None, networks=None, device=None, log=lambda message: None)
```

Holds the models that are needed to compile. They are loaded on first use, so one compiler can write many programs.

| Argument | Meaning |
|---|---|
| `reader` | a `Reader` that is already loaded |
| `networks` | your own [trained networks](training.md) instead of the released ones |
| `device` | device of the embedding models, such as `"cuda"`; chosen automatically by default |
| `log` | a function that receives progress messages, such as `print` |

```python
compiler.compile(question, options, texts=(), answers=None, labels=None, teacher=None)
```

Writes the program of a question and returns a `Program`.

| Argument | Meaning |
|---|---|
| `question` | the question, as a person would ask it |
| `options` | names of the answers, at least two |
| `texts` | past inputs without labels; a few hundred are enough |
| `answers` | for every text the answer of some model, or `None`; may be wrong |
| `labels` | for every text the answer of a person, or `None`; replaces the answer of a model |
| `teacher` | a language model that is asked about a part of the texts first |

An answer is the name of an option or a mapping from options to probabilities.

### Language models

```python
from oqd.teacher import MLXTeacher, TransformersTeacher

compiler.compile(question, options, texts, teacher=MLXTeacher())
```

`MLXTeacher()` loads the model of the paper on Apple silicon. `TransformersTeacher("org/name")` loads a causal language model with a chat template from the Hugging Face hub. The options get letters in the prompt, and the probabilities of these letters after one forward pass are the answer. For any other model, derive a class from `oqd.teacher.Teacher`, set `tokenizer` and implement `last_logits`.

## Program

One key and one bias per option.

| Call | Result |
|---|---|
| `program.decide(reader, texts)` | the best option and its probability for every text |
| `program(vectors)` | probabilities for vectors of the reader, shape (texts, options) |
| `program.subset(options)` | the same question with fewer options or in another order, without compiling again |
| `program.save(path)`, `Program.load(path)` | one `.npz` file; keys are stored as 8-bit integers |
| `program.question`, `program.options`, `program.info` | the question, its options and notes about the compilation |

## Reader and OnnxReader

```python
Reader(path=None, device="cpu", threads=None)
OnnxReader(onnx, path=None, threads=1)
```

Calling a reader with a list of texts returns their vectors, shape (texts, 3328): the final embedding with 1,024 numbers, then the mean hidden state of each of the six layers with 384 numbers. One reader serves every program. `OnnxReader` needs the file written by `oqd export` and is about twice as fast on short texts.

A text of more than 510 tokens is reduced to its first 382 and its last 127 tokens. Characters after the first 8,000 are not read.

## compile_vectors

```python
compile_vectors(names, items, answers=None, source=None)
```

Writes a classifier in any embedding space: other text models, images, sounds. The result is a function from vectors to probabilities.

| Argument | Shape | Meaning |
|---|---|---|
| `names` | (K, d) | embeddings of the class names |
| `items` | (N, d) | embeddings of unlabeled items |
| `answers` | (N, K) | optional probabilities; a row of zeros where there is no answer |
| `source` | (N,) | optional: 1 for an answer of a model, 2 for an answer of a person, 0 for none |

## Environment variables

| Variable | Meaning |
|---|---|
| `OQD_MODELS` | folder with local copies of the models, named `org__name` |
| `OQD_DATA` | the same for the datasets of the benchmarks |
