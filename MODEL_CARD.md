# Model card: learned compiler

## Models

| File in `src/oqd/weights` | Parameters | Role |
|---|---|---|
| `compiler_1.safetensors` | 238,885 | treats answers of models and of people alike |
| `compiler_2.safetensors` | 240,937 | tells them apart and also starts from a second fit |
| `mean_mxbai.npy`, `mean_qwen3.npy` | | mean vectors of the two embedding models on public texts |
| `reader_layers.npz` | | mean and spread of the reader's layers on public texts |

Both networks run on every task and their programs are averaged. Released in December 2026 by Hieu Phan ([OpenQuiz](https://openquiz.ai)) under Apache 2.0.

**Input:** unit vectors of K option names and N unlabeled texts (or other items) from one embedding model and, optionally, answers for some of the texts, marked as coming from a model or from a person. **Output:** K keys and K biases in the same space.

The full pipeline uses these open models, all under Apache 2.0:

| Model | Size | Used |
|---|---|---|
| [MongoDB/mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt) | 23M | the reader, for every decision |
| [mixedbread-ai/mxbai-embed-large-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) | 335M | at compile time |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 596M | at compile time |
| [Qwen3.5-9B in 4 bits](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) | 9B | at compile time, optional |

## Intended use

Questions with a fixed list of answers that are asked about many texts: routing tickets, detecting intents, sorting documents by topic, flagging content for review. The compiler also works on vectors of other models, including CLIP and CLAP.

It is not meant for questions whose options change with every input, for open-ended answers, or as the only basis of decisions about people.

## Training

- **Tasks:** 712 tasks with 260,922 texts from public collections and from an open language model that was run locally (Qwen3-4B-Instruct-2507). One training example is one task with a random subset of the options.
- **Evidence:** none, a few true labels, simulated answers, or real answers of Qwen3.5-4B on 360 of the tasks. The 9B model that provides the evidence in the tests did not take part in training.
- **Held out:** every dataset family and source that belongs to a test suite, and every text that shares eight consecutive words with a test text.
- **Compute:** 4,000 steps per network, about half an hour on one Apple M5 laptop.

The texts are not redistributed, because the collections keep the terms of their sources. Some of these terms allow research only. Check whether this matters for your use.

## Evaluation

44 public tasks in two suites, scored without human labels: 77.3 / 73.1 (accuracy / macro-F1, percent) on the 22 tasks of the domain suite and 76.8 / 73.0 on BTZSC with answers of the 9B model; 66.2 / 62.9 and 69.5 / 66.7 without. Scores for every task: [docs/results.md](docs/results.md).

## Limitations

- One vector per text has to hold everything that the question needs. Tasks that compare details across a long text, such as checking a summary against its source, stay close to chance (TrueTeacher: 52.2% accuracy).
- Of a text with more than 510 tokens, the reader sees the first 382 and the last 127. Characters after the first 8,000 are not read.
- All test tasks are in English.
- Programs inherit consistent errors of the language model that supplied the answers. Decisions checked by people (`--labels`) help: on the development tasks, 30 checks raise the accuracy from 56.1% to 58.9%.
- Probabilities are close to calibrated with answers of a language model (calibration error 5 to 8 points). Without, programs are too cautious: they are right 11 to 13 points more often than their probabilities say.
