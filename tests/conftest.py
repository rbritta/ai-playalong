from pathlib import Path

import pytest

from ai_playalong.synth import write_demo


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """The synthesized demo song: stems, the mix, the chart, and what the song really plays."""
    return write_demo(tmp_path_factory.mktemp("demo"))


@pytest.fixture(scope="session")
def aligned(demo):
    """The demo's stems aligned with its chart (once: each alignment takes seconds)."""
    from ai_playalong import align

    return align(demo["stems"], Path(demo["chart"]).read_text(encoding="utf-8"))


@pytest.fixture
def fake_demucs(monkeypatch):
    """Demucs replaced by a function that writes what it would: one file per stem, the piano silent."""
    import subprocess

    import numpy as np
    import soundfile as sf

    from ai_playalong import separation
    from ai_playalong.separation import MODEL

    calls = []
    real_run = separation._run

    def run(cmd, timeout=None, progress=False, cwd=None, stems=("drums", "bass", "vocals", "guitar", "piano", "other"), code=0):
        calls.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / MODEL / Path(cmd[-1]).stem
        out.mkdir(parents=True)
        mp3 = "--mp3" in cmd and "MP3" in sf.available_formats()
        t = np.arange(22050) / 22050
        for i, s in enumerate(stems):
            loud = 0.0 if s == "piano" else 0.1 * (i + 1)
            # a tone whose loudness is `loud`; real MP3 when libsndfile can write it, so the decoding runs too
            y = loud * np.sqrt(2) * np.sin(2 * np.pi * 440 * t)
            sf.write(out / f"{s}{'.mp3' if '--mp3' in cmd else '.wav'}", y, 22050, format="MP3" if mp3 else "WAV")
        return subprocess.CompletedProcess(cmd, code, "", "")

    run.__wrapped__ = real_run
    monkeypatch.setattr(separation, "_demucs_installed", lambda: True)
    monkeypatch.setattr(separation, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(separation, "_run", run)
    return calls
