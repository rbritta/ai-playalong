# Instructions for AI agents working on ai-playalong

- Read `README.md` (what it does, how it works, its limits) and `src/ai_playalong/aligner.py` (`align`) first.
- Run `pytest`, `ruff check .`, `ruff format --check .` and `python scripts/check_public.py` before you say a change is done.
- Tests never run Demucs, download anything or read a real recording: they use the synthesized songs of `ai_playalong.synth` and a fake Demucs subprocess.
- A change to the aligner's weights or thresholds moves the README's demo output and its limits: update them in the same commit.
- Chord names in results are the ones that sound; a chart's shapes are kept beside them. Keep that split.
- Everything in this repository is in English. No real names, paths or email addresses: the publication guard fails on them.
