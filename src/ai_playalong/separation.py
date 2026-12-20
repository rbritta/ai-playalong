"""Split a song into drums, bass, vocals, guitar, piano and other with Demucs (htdemucs_6s), the model with a guitar stem.

Demucs is optional and heavy (it brings PyTorch): `pip install "ai-playalong[separate]"`. It uses a GPU when
PyTorch sees one; on a CPU a four-minute song takes a few minutes.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .aligner import STEMS, load

MODEL = "htdemucs_6s"


class SeparationError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def separate(audio: str | os.PathLike, out_dir: str | os.PathLike, *, mp3: bool = True) -> dict:
    """Write one file per stem into out_dir and return {stem: {"path": ..., "db": mean loudness}}.

    A stem near -60 dB or below is silence: the song has no such instrument, and a player may hide it."""
    if importlib.util.find_spec("demucs") is None:
        raise SeparationError('Demucs is not installed: pip install "ai-playalong[separate]"')
    audio, out = Path(audio), Path(out_dir)
    if not audio.is_file():
        raise FileNotFoundError(f"no such file: {audio}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ai-playalong-"))
    ext = ".mp3" if mp3 else ".wav"
    try:
        encode = ["--mp3", "--mp3-bitrate", "192"] if mp3 else []
        r = _run([sys.executable, "-X", "utf8", "-m", "demucs", "-n", MODEL, *encode, "-o", str(tmp), str(audio)])
        if r.returncode != 0:
            last = (r.stderr or "").strip().splitlines()[-1:] or ["no message"]
            raise SeparationError(f"demucs failed: {last[0][:300]}")
        produced = tmp / MODEL / audio.stem
        stems = {}
        for name in STEMS:
            src = produced / f"{name}{ext}"
            if not src.is_file():
                continue
            dst = out / f"{name}{ext}"
            shutil.move(str(src), dst)
            y = load(dst, sr=11025)
            rms = float(np.sqrt(np.mean(y**2))) if y.size else 0.0
            stems[name] = {"path": str(dst), "db": round(20 * np.log10(rms + 1e-9), 1)}
        if "guitar" not in stems:
            raise SeparationError("the separation produced no guitar stem")
        return stems
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
