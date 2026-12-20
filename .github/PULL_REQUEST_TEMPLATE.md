## What changed

<!-- One or two sentences. Link the issue it closes, if any. -->

## Why

<!-- The problem it solves, or what it makes possible. -->

## How it was tested

<!-- The tests added or changed, and what you checked by hand (OS, a real song, Demucs on GPU or CPU). -->

## Checklist

- [ ] Tests cover the change; a bug fix comes with a test that fails without it
- [ ] `pytest`, `ruff check .` and `ruff format --check .` pass
- [ ] `CHANGELOG.md` has a line for the change
- [ ] README and AGENTS.md describe the change, when the API, an option, a number or the behavior changed
- [ ] Only synthesized audio and made-up charts in examples and tests
- [ ] `python scripts/check_public.py` passes (English only, no personal data)
