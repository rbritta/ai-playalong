# Instructions for AI agents working on ai-playalong

- Read `README.md` (what it does, how it works, its limits) and `src/ai_playalong/aligner.py` (`align`) first.
- Run `pytest`, `ruff check .`, `ruff format --check .`, `mypy` and `python scripts/check_public.py` before you say a change is done.
- What `align` returns is declared in `src/ai_playalong/result.py`. A new field goes there too; removing or renaming one, or changing what it holds, raises `RESULT_VERSION` and gets a line in the changelog.
- Tests never run Demucs, download anything or read a real recording: they use the synthesized songs of `ai_playalong.synth` and a fake Demucs subprocess.
- A change to the aligner's weights or thresholds moves the README's demo output and its limits: update them in the same commit. Measure it first on songs from `ai_playalong.synth.render` (tempo, chord lengths, detuning, drums that come in late, slash chords), and say in the commit what moved.
- `benchmarks/guitarset.py` measures the aligner on GuitarSet (see `benchmarks/README.md`). Tune weights and thresholds on its calibration split only, never on the test split, and publish the test number that comes out, better or worse. The data stays outside git.
- A doubt costs the player a listen. Prefer missing a doubtful bar to flagging a chord the guitarist merely colored (a sus, a 7th, an inversion).
- Chord names in results are the ones that sound; a chart's shapes are kept beside them. Keep that split.
- Everything in this repository is in English. No real names, paths or email addresses: the publication guard fails on them.
