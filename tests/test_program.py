import json

import numpy as np
import pytest

from oqd import Program
from oqd.compiler import Compiler, answer_table, pick_examples
from oqd.reader import EMBEDDING
from oqd.teacher import Teacher, shorten


@pytest.fixture
def program():
    rng = np.random.default_rng(0)
    keys = np.concatenate([rng.normal(size=(4, EMBEDDING)), 1e-3 * rng.normal(size=(4, 2304))], 1)
    return Program("Which team?", ["billing", "bug", "sales", "other"], keys, rng.normal(size=4))


def vectors(n=50):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, EMBEDDING))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.concatenate([x, 5 * rng.normal(size=(n, 2304))], 1).astype(np.float32)


def test_probabilities(program):
    p = program(vectors())
    assert p.shape == (50, 4) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_file_is_small_and_exact_enough(program, tmp_path):
    path = tmp_path / "team.npz"
    program.save(path)
    again = Program.load(path)
    assert path.stat().st_size < 20_000
    assert (again.question, again.options) == (program.question, program.options)
    assert np.abs(program(vectors()) - again(vectors())).max() < 0.02


def test_subset_needs_no_new_compilation(program):
    small = program.subset(["sales", "billing"])
    p, q = program(vectors())[:, [2, 0]], small(vectors())
    assert np.allclose(p / p.sum(1, keepdims=True), q, atol=1e-5)


def test_decide(program):
    answers = program.decide(lambda texts: vectors(len(texts)), ["a", "b"])
    assert len(answers) == 2 and all(o in program.options for o, _ in answers)


def test_wrong_sizes_are_rejected():
    with pytest.raises(ValueError):
        Program("q", ["a", "b"], np.zeros((3, 10)), np.zeros(3))


def test_answers():
    table = answer_table(["a", None, {"a": 1, "b": 3}], ["a", "b"])
    assert table.tolist() == [[1, 0], [0, 0], [0.25, 0.75]]
    with pytest.raises(ValueError, match="unknown option"):
        answer_table(["c"], ["a", "b"])


def test_repeated_texts_keep_the_best_evidence():
    texts, table, source = Compiler._gather(
        ["x", "y", "x", " ", "x"], ["a", "b"], [None, "a", "a", None, None], ["b"] + [None] * 4
    )
    assert texts == ["x", "y"]
    assert source.tolist() == [2, 1] and table.tolist() == [[0, 1], [1, 0]]


def test_examples_need_agreement():
    program = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.6, 0.4]])
    answers = np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.9, 0.1]])
    assert pick_examples(program, answers, ["t"] * 4, 1) == [(0, 0), (2, 1)]


class EchoTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, **_):
        return f"<{messages[0]['content']}>"


class LongestOption(Teacher):
    tokenizer = EchoTokenizer()

    def last_logits(self, prefix, rows, ids):
        out = np.zeros((len(rows), len(ids)), np.float32)
        for i, row in enumerate(rows):
            lines = "".join(map(chr, row)).split("Question about the text: ")[1].split("\n")
            options = [x[3:] for x in lines if x[1:3] == ". "]
            out[i, int(np.argmax([len(o) for o in options]))] = 5
        return out


def test_teacher_undoes_the_shuffling_of_the_options():
    options = ["a", "bbb", "cc"]
    z = LongestOption().answer(["one", "two", "three"], "which?", options)
    assert z.argmax(1).tolist() == [1, 1, 1]
    assert np.allclose(np.exp(z).sum(1), 1, atol=1e-5)


def test_teacher_shows_only_the_shortlist():
    options = ["a", "bbb", "cc", "dddd"]
    z = LongestOption().answer(
        ["one", "two"], "which?", options, [("x", 0)], np.array([[0, 1], [2, 3]])
    )
    assert z.argmax(1).tolist() == [1, 3]
    assert (z[0, 2:] < -20).all() and (z[1, :2] < -20).all()


def test_long_texts_keep_both_ends():
    assert shorten("a" * 50 + "b" * 50, 40) == "a" * 30 + " ... " + "b" * 10


def test_program_file_is_plain_json_and_arrays(program, tmp_path):
    program.save(tmp_path / "p.npz")
    with np.load(tmp_path / "p.npz", allow_pickle=False) as z:
        assert json.loads(str(z["meta"]))["question"] == "Which team?"
