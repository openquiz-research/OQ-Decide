# Contributing

Bug reports, questions and pull requests are welcome.

```sh
pip install -e ".[dev,onnx,bench]"
ruff check . && ruff format --check .
pytest              # seconds, no downloads
pytest -m models    # end to end, downloads about 2 GB
```

- **Bugs:** include the command, the full error message, your operating system and the versions of `torch` and `transformers`. A question file and a few made-up texts that show the problem help most. Please do not post private data.
- **Changes to the compiler or the solver:** run `python benchmarks/run.py domain --evidence texts` and report the difference in the pull request. Do not tune on the test suites.
- **New results:** if you compile programs for a public benchmark, we are happy to link them.
