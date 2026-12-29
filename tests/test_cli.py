import json

import pytest

from oqd.cli import main, read_lines


def test_text_and_json_lines(tmp_path):
    (tmp_path / "a.txt").write_text("one\n\ntwo\n")
    (tmp_path / "a.jsonl").write_text('"one\\nline two"\nnull\n{"yes": 0.7}\n')
    assert read_lines(str(tmp_path / "a.txt")) == ["one", "two"]
    assert read_lines(str(tmp_path / "a.jsonl")) == ["one\nline two", None, {"yes": 0.7}]


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"question": "q"}), "[1]"])
def test_wrong_input_gives_a_message(tmp_path, content):
    path = tmp_path / "question.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(SystemExit, match="^oqd: "):
        main(["compile", str(path), "-o", str(tmp_path / "out.npz")])
