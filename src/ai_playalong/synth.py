"""A made-up song, synthesized: stems, the mix and a chart, so the demo and the tests need no recording.

The chart is written for a capo on the 2nd fret, leaves out the last verse (a chart does not repeat what
was already written), and is wrong about one chord, so aligning it shows a jump back and a doubt.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .chords import parse_chord

SR = 22050

# what the song plays (sounding), as (section, chords); each chord lasts `beats_per_chord` beats
DEMO_SONG = [
    ("Verse", ["A", "E", "F#m", "D", "A", "E", "F#m", "D"]),
    ("Chorus", ["D", "E", "A", "G"]),
    ("Verse", ["A", "E", "F#m", "D", "A", "E", "F#m", "D"]),
]
DEMO_CHART = """Demo song (synthesized)
Capo 2

[Verse]
G       D        Em      C       (2x)
a line of lyrics under the chords

[Chorus]
C       D        G       Em
the chorus line
"""


def _note(midi: float, n: int, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12)
    y = sum(a * np.sin(2 * np.pi * f * h * t) for h, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)))
    return y * np.exp(-decay * t)


def render(song: list[tuple[str, list[str]]], bpm: float = 100.0, beats_per_chord: int = 4, seed: int = 0) -> tuple[dict, list[dict]]:
    """The stems {'guitar', 'bass', 'drums'} as arrays at SR, and the truth: [{'start', 'end', 'chord', 'section'}]."""
    beat = 60.0 / bpm
    chords = [(sec, c) for sec, cs in song for c in cs]
    n = int((len(chords) * beats_per_chord * beat + 1.0) * SR)
    guitar, bass, drums = np.zeros(n), np.zeros(n), np.zeros(n)
    rng = np.random.default_rng(seed)
    truth = []
    nb = int(beat * SR)
    for k, (sec, name) in enumerate(chords):
        c = parse_chord(name)
        start = k * beats_per_chord * beat
        truth.append({"start": round(start, 3), "end": round(start + beats_per_chord * beat, 3), "chord": name, "section": sec})
        # a strummed voicing: the root low, the chord tones between G3 and F#4
        voicing = [40 + (c.root - 4) % 12] + [55 + (p - 7) % 12 for p in c.notes]
        for b in range(beats_per_chord):
            at = int((start + b * beat) * SR)
            for j, m in enumerate(voicing):
                o = at + int(j * 0.012 * SR)
                seg = _note(m, min(nb, n - o), 2.5)
                guitar[o : o + len(seg)] += seg * (0.8 if j == 0 else 0.5)
            seg = _note(28 + (c.root - 4) % 12, min(nb, n - at), 1.5)
            bass[at : at + len(seg)] += seg
            # a kick on every beat, a snare on 2 and 4
            kick = _note(33, min(int(0.15 * SR), n - at), 25.0)
            drums[at : at + len(kick)] += kick
            if b % 2 == 1:
                snare = rng.standard_normal(min(int(0.12 * SR), n - at)) * np.exp(-30 * np.arange(min(int(0.12 * SR), n - at)) / SR)
                drums[at : at + len(snare)] += 0.6 * snare
    stems = {k: v / (np.abs(v).max() + 1e-9) * 0.5 for k, v in (("guitar", guitar), ("bass", bass), ("drums", drums))}
    return stems, truth


def write_demo(folder: str | os.PathLike, song: list[tuple[str, list[str]]] | None = None, chart: str | None = None, **kw) -> dict:
    """Write folder/stems/*.wav, folder/song.wav (the mix) and folder/chart.txt; return their paths and the truth."""
    import soundfile as sf

    out = Path(folder)
    (out / "stems").mkdir(parents=True, exist_ok=True)
    stems, truth = render(song or DEMO_SONG, **kw)
    for name, y in stems.items():
        sf.write(out / "stems" / f"{name}.wav", y, SR, subtype="PCM_16")
    mix = sum(stems.values())
    sf.write(out / "song.wav", mix / (np.abs(mix).max() + 1e-9) * 0.8, SR, subtype="PCM_16")
    (out / "chart.txt").write_text(DEMO_CHART if chart is None else chart, encoding="utf-8")
    return {"stems": str(out / "stems"), "song": str(out / "song.wav"), "chart": str(out / "chart.txt"), "truth": truth}
