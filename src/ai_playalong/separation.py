"""Split a song into drums, bass, vocals, guitar, piano and other with Demucs (htdemucs_6s), the model with a guitar stem.

Demucs is optional and heavy (it brings PyTorch): `pip install "ai-playalong[separate]"`. It reads the song
through ffmpeg, which must be on the PATH, and downloads its model (about 50 MB) the first time. It uses a GPU
when PyTorch sees one; on a CPU a four-minute song takes several minutes.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TypedDict

import numpy as np

from .aligner import STEMS, load

MODEL = "htdemucs_6s"


class SeparationError(RuntimeError):
    pass


def _demucs_installed() -> bool:
    return importlib.util.find_spec("demucs") is not None


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


class Stem(TypedDict):
    """A stem `separate` wrote: its file, and its mean loudness in dB."""

    path: str
    db: float


def _run(cmd: list[str], timeout: float | None, progress: bool, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    # with progress, Demucs draws its bar on our stderr and an error is only its exit code
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=None if progress else subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def separate(
    audio: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    mp3: bool = True,
    timeout: float | None = None,
    progress: bool = False,
) -> dict[str, Stem]:
    """Write one file per stem into out_dir and return {stem: {"path": ..., "db": mean loudness}}.

    A stem near -50 dB or below is silence with a little bleed: the song has no such instrument, and a player may
    hide it.
    mp3=False writes WAV (decoded from Demucs's MP3, so no extra audio backend is needed). `timeout` stops Demucs
    after that many seconds; `progress` lets it draw its progress bar on stderr."""
    if not _demucs_installed():
        raise SeparationError('Demucs is not installed: pip install "ai-playalong[separate]"')
    if not _ffmpeg():
        raise SeparationError("Demucs reads the song through ffmpeg, which is not on the PATH: install ffmpeg")
    audio, out = Path(audio).resolve(), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"no such file: {audio}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ai-playalong-"))
    try:
        # the absolute path never starts with "-", so a file named like an option stays a file; -P and the temp
        # folder as the working directory keep a demucs.py (or torch.py) lying in the user's folder from running
        cmd = [sys.executable, "-P", "-X", "utf8", "-m", "demucs", "-n", MODEL, "--mp3", "--mp3-bitrate", "192", "-o", str(tmp), str(audio)]
        try:
            r = _run(cmd, timeout, progress, cwd=tmp)
        except subprocess.TimeoutExpired:
            raise SeparationError(f"demucs did not finish in {timeout:g} s") from None
        if r.returncode != 0:
            last = (r.stderr or "").strip().splitlines()[-1:] or [f"exit code {r.returncode}"]
            raise SeparationError(f"demucs failed: {last[0][:300]}")
        produced = tmp / MODEL / audio.stem
        stems: dict[str, Stem] = {}
        for name in STEMS:
            src = produced / f"{name}.mp3"
            if not src.is_file():
                continue
            if mp3:
                dst = out / f"{name}.mp3"
                shutil.move(str(src), dst)
            else:
                import librosa
                import soundfile as sf

                y, sr = librosa.load(str(src), sr=None, mono=False)
                dst = out / f"{name}.wav"
                sf.write(dst, y.T if y.ndim > 1 else y, sr, subtype="PCM_16")
            y = load(dst, sr=11025)
            rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
            stems[name] = {"path": str(dst), "db": round(20 * np.log10(rms + 1e-9), 1)}
        if "guitar" not in stems:
            raise SeparationError("the separation produced no guitar stem")
        return stems
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
