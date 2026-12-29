# Training a compiler

One training example is one task. The sampler draws a source, a random subset of its options, unlabeled texts with uneven class shares and some evidence about them. The network writes a program, and the loss is the cross-entropy of that program on other texts of the task. All corrections start at zero, so training begins at the hand-designed fit and can only learn to improve it.

## 1. Collect sources

A source is a labeled dataset. Write one `.jsonl` file per source: a line that describes it, then one line per text.

```json
{"question": "What is the topic of this article?"}
{"text": "Shares of the carmaker fell by ...", "label": "business"}
{"text": "The striker scored twice in ...", "label": "sports"}
```

Names of the classes should be words that a person would understand. Add `"uninformative": true` to the first line if the names alone say nothing, such as yes and no. Keep everything out that belongs to a test set of yours.

Variety matters more than size: many sources with different kinds of labels teach the network more than a few large ones. A handful of larger sources, with several hundred texts for their most frequent classes, teaches it when to leave the starting point unchanged.

## 2. Build a pack

```sh
python training/pack.py sources/ pack/ --llm
```

This embeds all texts and class names in two spaces (mxbai-embed-large and the reader), measures how much of each source can be learned at all, and lets a language model answer up to 300 texts per source. Its real errors are what the compiler learns to correct. Without `--llm`, errors are simulated.

A pack is a folder of arrays:

| File | Content |
|---|---|
| `index.npz` | the sources: for every option the indices of its texts |
| `texts_SPACE.npy` | unit vectors of all texts in one embedding space |
| `options_SPACE.npy` | unit vectors of all option names in the same space |
| `answers/ID.npy` | log-probabilities that a language model gave for a source, optional |

## 3. Train

```sh
python training/train.py pack/ compiler_1.safetensors --first    # treats all answers alike
python training/train.py pack/ compiler_2.safetensors            # tells answers of people apart
```

4,000 steps take 30 to 40 minutes on an Apple M5 laptop. The log compares the network with the hand-designed fit from which it starts:

```
step   250  loss of the hand-designed fit 1.078  of the network 0.999  accuracy 0.610  2.1 min
step   500  loss of the hand-designed fit 1.093  of the network 0.969  accuracy 0.610  4.0 min
step   750  loss of the hand-designed fit 1.084  of the network 0.948  accuracy 0.615  6.0 min
...
step  3750  loss of the hand-designed fit 1.031  of the network 0.849  accuracy 0.637  38.1 min
step  4000  loss of the hand-designed fit 1.054  of the network 0.872  accuracy 0.631  40.0 min
```

Use the result with

```python
from oqd import Compiler
from oqd.network import CompilerNetwork

networks = [CompilerNetwork.load(f"compiler_{i}.safetensors") for i in (1, 2)]
compiler = Compiler(networks=networks)
```

## The training data of the paper

The released networks were trained on 712 tasks with 260,922 texts, taken from public collections and from texts written by an open language model. The collections keep the terms of their sources and are not redistributed here. The two settings of the sampler, `Mix()` and `FIRST` in [training/data.py](../training/data.py), are those of the paper.
