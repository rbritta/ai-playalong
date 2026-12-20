"""Demucs never runs here: the subprocess is replaced by one that writes what Demucs would."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ai_playalong import separation
from ai_playalong.separation import MODEL, SeparationError, separate


@pytest.fixture
def song(tmp_path):
    f = tmp_path / "My Song.wav"
    sf.write(f, np.zeros(1000), 22050)
    return f


@pytest.fixture
def fake_demucs(monkeypatch):
    calls = []

    def run(cmd, stems=("drums", "bass", "vocals", "guitar", "piano", "other"), code=0):
        calls.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / MODEL / Path(cmd[-1]).stem
        out.mkdir(parents=True)
        ext = ".mp3" if "--mp3" in cmd else ".wav"
        for i, s in enumerate(stems):
            loud = 0.0 if s == "piano" else 0.1 * (i + 1)
            # the extension is what the code looks for; the bytes are WAV either way, which librosa reads
            sf.write(out / f"{s}{ext}", np.full(2205, loud), 22050, format="WAV")
        return subprocess.CompletedProcess(cmd, code, "", "")

    monkeypatch.setattr(separation.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(separation, "_run", run)
    return calls


def test_stems_are_moved_out_with_their_loudness(song, tmp_path, fake_demucs):
    stems = separate(song, tmp_path / "out", mp3=False)
    assert list(stems) == ["drums", "bass", "vocals", "guitar", "piano", "other"]
    assert Path(stems["guitar"]["path"]).parent == tmp_path / "out"
    assert stems["piano"]["db"] < -100  # silence: no piano in this song
    assert -25 < stems["drums"]["db"] < -15
    assert "--mp3" not in fake_demucs[0] and MODEL in fake_demucs[0]


def test_mp3_is_asked_for_by_default(song, tmp_path, fake_demucs):
    stems = separate(song, tmp_path / "out")
    assert stems["guitar"]["path"].endswith("guitar.mp3")
    assert "--mp3" in fake_demucs[0]


def test_a_failed_run_says_why(song, tmp_path, monkeypatch, fake_demucs):
    monkeypatch.setattr(separation, "_run", lambda cmd: subprocess.CompletedProcess(cmd, 1, "", "loading\nRuntimeError: out of memory\n"))
    with pytest.raises(SeparationError, match="out of memory"):
        separate(song, tmp_path / "out")


def test_no_guitar_stem_is_an_error(song, tmp_path, monkeypatch, fake_demucs):
    run = separation._run
    monkeypatch.setattr(separation, "_run", lambda cmd: run(cmd, stems=("drums", "bass")))
    with pytest.raises(SeparationError, match="no guitar"):
        separate(song, tmp_path / "out")


def test_without_demucs_it_says_how_to_install(song, tmp_path, monkeypatch):
    monkeypatch.setattr(separation.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SeparationError, match=r"ai-playalong\[separate\]"):
        separate(song, tmp_path / "out")


def test_a_missing_song(tmp_path, fake_demucs):
    with pytest.raises(FileNotFoundError):
        separate(tmp_path / "nope.mp3", tmp_path / "out")
