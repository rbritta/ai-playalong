"""Demucs never runs here: the subprocess is replaced by one that writes what Demucs would."""

import subprocess
import sys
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

    def run(cmd, timeout=None, progress=False, cwd=None, stems=("drums", "bass", "vocals", "guitar", "piano", "other"), code=0):
        calls.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / MODEL / Path(cmd[-1]).stem
        out.mkdir(parents=True)
        ext = ".mp3" if "--mp3" in cmd else ".wav"
        for i, s in enumerate(stems):
            loud = 0.0 if s == "piano" else 0.1 * (i + 1)
            # the extension is what the code looks for; the bytes are WAV either way, which librosa reads
            sf.write(out / f"{s}{ext}", np.full(2205, loud), 22050, format="WAV")
        return subprocess.CompletedProcess(cmd, code, "", "")

    monkeypatch.setattr(separation, "_demucs_installed", lambda: True)
    monkeypatch.setattr(separation, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(separation, "_run", run)
    return calls


def test_stems_are_moved_out_with_their_loudness(song, tmp_path, fake_demucs):
    stems = separate(song, tmp_path / "out", mp3=False)
    assert list(stems) == ["drums", "bass", "vocals", "guitar", "piano", "other"]
    assert Path(stems["guitar"]["path"]).parent == tmp_path / "out"
    assert stems["guitar"]["path"].endswith("guitar.wav")
    assert sf.info(stems["guitar"]["path"]).format == "WAV"
    assert stems["piano"]["db"] < -100  # silence: no piano in this song
    assert -25 < stems["drums"]["db"] < -15
    assert MODEL in fake_demucs[0]
    # -P: a demucs.py in the user's folder must not run instead of Demucs
    assert fake_demucs[0][1] == "-P"


def test_mp3_is_asked_for_by_default(song, tmp_path, fake_demucs):
    stems = separate(song, tmp_path / "out")
    assert stems["guitar"]["path"].endswith("guitar.mp3")
    assert "--mp3" in fake_demucs[0]


def test_a_failed_run_says_why(song, tmp_path, monkeypatch, fake_demucs):
    monkeypatch.setattr(
        separation, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, "", "loading\nRuntimeError: out of memory\n")
    )
    with pytest.raises(SeparationError, match="out of memory"):
        separate(song, tmp_path / "out")


def test_no_guitar_stem_is_an_error(song, tmp_path, monkeypatch, fake_demucs):
    run = separation._run
    monkeypatch.setattr(separation, "_run", lambda cmd, *a, **k: run(cmd, stems=("drums", "bass")))
    with pytest.raises(SeparationError, match="no guitar"):
        separate(song, tmp_path / "out")


def test_without_demucs_it_says_how_to_install(song, tmp_path, monkeypatch):
    monkeypatch.setattr(separation, "_demucs_installed", lambda: False)
    with pytest.raises(SeparationError, match=r"ai-playalong\[separate\]"):
        separate(song, tmp_path / "out")


def test_without_ffmpeg_it_says_so_before_starting(song, tmp_path, fake_demucs, monkeypatch):
    monkeypatch.setattr(separation, "_ffmpeg", lambda: None)
    with pytest.raises(SeparationError, match="ffmpeg"):
        separate(song, tmp_path / "out")
    assert fake_demucs == []


def test_a_timeout_stops_it(song, tmp_path, fake_demucs, monkeypatch):
    def slow(cmd, timeout, progress, cwd=None):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(separation, "_run", slow)
    with pytest.raises(SeparationError, match="did not finish in 5 s"):
        separate(song, tmp_path / "out", timeout=5)


def test_a_file_named_like_an_option_is_passed_as_a_path(tmp_path, fake_demucs, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sf.write(tmp_path / "-n.wav", np.zeros(1000), 22050)
    separate("-n.wav", tmp_path / "out")
    assert fake_demucs[0][-1] == str(tmp_path / "-n.wav")


def test_the_runner_waits_for_the_process_and_keeps_its_error():
    r = separation._run([sys.executable, "-c", "import sys; sys.stderr.write('boom')"], 30, False)
    assert r.returncode == 0 and r.stderr == "boom"
    with pytest.raises(subprocess.TimeoutExpired):
        separation._run([sys.executable, "-c", "import time; time.sleep(5)"], 0.3, False)


def test_a_missing_song(tmp_path, fake_demucs):
    with pytest.raises(FileNotFoundError):
        separate(tmp_path / "nope.mp3", tmp_path / "out")
