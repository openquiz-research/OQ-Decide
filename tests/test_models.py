from pathlib import Path

import numpy as np
import pytest

from oqd import Compiler, OnnxReader, Program, Reader
from oqd.cli import main
from oqd.reader import export_onnx

pytestmark = pytest.mark.models
EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture(scope="module")
def reader():
    return Reader()


def test_reader_does_not_depend_on_the_batch(reader):
    texts = ["short", "a much longer text " * 40, "", "Xin chào, tôi muốn đổi mật khẩu"]
    together = reader(texts)
    assert together.shape == (4, 3328)
    assert np.allclose(together, np.concatenate([reader([t]) for t in texts]), atol=1e-4)
    assert reader([]).shape == (0, 3328)


def test_onnx_gives_the_same_vectors(reader, tmp_path):
    pytest.importorskip("onnxruntime")
    export_onnx(tmp_path / "reader.onnx")
    texts = ["I lost my card", "what is my balance " * 30]
    assert np.allclose(reader(texts), OnnxReader(tmp_path / "reader.onnx")(texts), atol=1e-4)


def test_bank_example(tmp_path, capsys):
    out = tmp_path / "bank.npz"
    main(["compile", str(EXAMPLES / "bank.json"), str(EXAMPLES / "bank_calls.txt"), "-o", str(out)])
    assert out.stat().st_size < 60_000
    texts, gold = (EXAMPLES / f for f in ("bank_new.txt", "bank_gold.txt"))
    main(["run", str(out), str(texts), "--gold", str(gold)])
    right = float(capsys.readouterr().err.rsplit(", ", 1)[1].split("%")[0])
    assert right > 95


def test_answers_of_people_change_the_program(reader):
    question, options = "How does the customer feel?", ["calm", "upset"]
    texts = ["this is the third time I call", "thanks, all good", "where is my parcel", "ok great"]
    compiler = Compiler(reader)
    a = compiler.compile(question, options, texts * 5)
    b = compiler.compile(question, options, texts * 5, labels=[None, None, "upset", None] * 5)
    assert a.info["texts"] == b.info["texts"] == 4 and b.info["labels"] == 1
    assert b(reader([texts[2]]))[0, 1] > a(reader([texts[2]]))[0, 1]


@pytest.mark.parametrize("n", [1, 2])
def test_very_few_texts_are_enough_to_run(reader, n):
    texts = ["the striker scored twice", "add salt and boil the pasta"]
    program = Compiler(reader).compile("What is it about?", ["football", "cooking"], texts[:n])
    assert np.isfinite(program.keys).all()
    assert [a for a, _ in program.decide(reader, texts)] == ["football", "cooking"]


def test_names_alone_make_a_program(reader):
    program = Compiler(reader).compile("What is it about?", ["football", "cooking"])
    assert isinstance(program, Program)
    answers = program.decide(reader, ["the striker scored twice", "add salt and boil the pasta"])
    assert [a for a, _ in answers] == ["football", "cooking"]
