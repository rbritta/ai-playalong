# Contributing to ai-playalong

Thanks for helping. Bug reports with a chart it misreads, a song it misaligns (say which, and where), and fixes are all welcome. For a large change, open an issue first so we can agree on the shape before you write the code.

## Set up

You need Python 3.11 or newer.

```sh
git clone https://github.com/rbritta/ai-playalong.git
cd ai-playalong
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # on Windows: .venv\Scripts\pip
```

Add the `separate` extra only to run Demucs for real; the tests do not need it.

## Run the checks

```sh
pytest                                  # everything, offline, in seconds
pytest --cov=ai_playalong --cov-branch  # with coverage
ruff check . && ruff format --check .   # lint and format, as CI runs them
mypy                                    # types, strict, over src
python scripts/check_public.py          # the publication guard
```

The tests synthesize their songs (`ai_playalong.synth`) and replace Demucs with a fake subprocess. They write only to temp folders. Please do not add copyrighted recordings or charts to the repository: describe the song in the issue instead.

A change to how the aligner hears or decides should also be measured on real recordings: [`benchmarks/`](benchmarks/) runs it on GuitarSet, with a calibration split to tune on and a test split that is only measured.

## Style

English everywhere: code, comments, docs, commit messages. Say why in comments, not what. One change per pull request, with its tests.

By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).
