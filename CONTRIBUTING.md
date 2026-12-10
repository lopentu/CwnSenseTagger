# Contributing

Bug reports, questions and pull requests are welcome. Please open an
[issue](https://github.com/lopentu/CwnSenseTagger/issues) before starting work on a large change,
so that the approach can be agreed first.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lopentu/CwnSenseTagger
cd CwnSenseTagger
uv sync
uvx pre-commit install   # optional: run Ruff and the lockfile check on each commit
```

## Checks

A pull request must pass the following checks, which CI also runs:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

The default test suite runs offline, using a stand-in for Chinese Wordnet and a small randomly
initialized BERT model. Tests that download the released model and the CWN data are marked
`network` and run with `uv run pytest -m network`. They are run weekly in CI.

## Guidelines

- Add or update tests for every change in behavior.
- Keep the public API typed; mypy runs in strict mode.
- Changes that affect predictions must keep the published results reproducible. Run
  `uv run python scripts/reproduce_paper.py` with the paper's test set if a change touches preprocessing,
  candidate selection or decoding.
- Describe user-visible changes in the `Unreleased` section of `CHANGELOG.md`.

By contributing, you agree that your contributions are licensed under GPL-3.0-only.
