"""A made-up song, synthesized: stems, the mix and a chart, so the demo and the tests need no recording.

The chart is written for a capo on the 2nd fret, leaves out the last verse (a chart does not repeat what
was already written), and is wrong about one chord, so aligning it shows a jump back and a doubt.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .aligner import SR
from .chords import Array, parse_chord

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


# the partials of a note, as (harmonic, level): four for the plain tone the demo uses, and twenty falling as 1/h
# for a plucked string, whose fifth partial is the major third two octaves up: what makes a minor chord hard to
# tell from a major one
TIMBRES = {
    "plain": ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)),
    "string": tuple((h, 1.0 / h) for h in range(1, 21)),
}


def _note(midi: float, n: int, decay: float, timbre: str = "plain") -> Array:
    t = np.arange(n) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12)
    y = sum(a * np.sin(2 * np.pi * f * h * t) for h, a in TIMBRES[timbre])
    return y * np.exp(-decay * t)


def dirty(y: Array, noise_db: float | None = None, drive: float = 0.0, seed: int = 0) -> Array:
    """A recording made worse, at the loudness it had: through an overdriven amplifier (tanh at a gain of `drive`
    over its peak; 8 is a crunch, 20 a fuzz), then with pink noise `noise_db` decibels under it (10 is loud hiss)."""
    level = float(np.sqrt(np.mean(y**2)))
    out = np.asarray(y, dtype=float)
    if drive > 0:
        out = np.tanh(drive * out / (np.abs(out).max() + 1e-9))
        out = out * level / (float(np.sqrt(np.mean(out**2))) + 1e-9)
    if noise_db is not None:
        spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(len(out)))
        pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), n=len(out))
        out = out + pink * level / (float(np.sqrt(np.mean(pink**2))) + 1e-9) * 10 ** (-noise_db / 20)
    return out


def render(
    song: list[tuple[str, list[str]]],
    bpm: float = 100.0,
    beats_per_chord: int | list[int] = 4,
    seed: int = 0,
    detune: float = 0.0,
    drums_from: float = 0.0,
    timbre: str = "plain",
    noise_db: float | None = None,
    drive: float = 0.0,
) -> tuple[dict[str, Array], list[dict[str, Any]]]:
    """The stems {'guitar', 'bass', 'drums'} as arrays at SR, and the truth: [{'start', 'end', 'chord', 'section'}].

    beats_per_chord: one number for every chord, or one per chord. detune: cents off A440 for the guitar and the
    bass (a band tuned by ear). drums_from: the drums come in at this second (an intro without drums). A slash
    chord's bass plays its slash note (G/B puts B in the bass). timbre: "plain", or "string" for the twenty partials
    of a plucked string. noise_db and drive make the guitar stem worse, as `dirty` does."""
    beat = 60.0 / bpm
    chords = [(sec, c) for sec, cs in song for c in cs]
    lengths = [beats_per_chord] * len(chords) if isinstance(beats_per_chord, int) else list(beats_per_chord)
    if len(lengths) != len(chords):
        raise ValueError("beats_per_chord needs one number per chord")
    n = int((sum(lengths) * beat + 1.0) * SR)
    guitar: Array = np.zeros(n)
    bass, drums = np.zeros(n), np.zeros(n)
    rng = np.random.default_rng(seed)
    truth = []
    nb = int(beat * SR)
    shift = detune / 100
    start = 0.0
    for (sec, name), length in zip(chords, lengths, strict=True):
        c = parse_chord(name)
        if c is None:
            raise ValueError(f"not a chord: {name!r}")
        truth.append({"start": round(start, 3), "end": round(start + length * beat, 3), "chord": name, "section": sec})
        # a strummed voicing: the bass note low, the chord tones between G3 and F#4
        voicing = [40 + (c.bass - 4) % 12] + [55 + (p - 7) % 12 for p in c.notes]
        for b in range(length):
            at = int((start + b * beat) * SR)
            for j, m in enumerate(voicing):
                o = at + int(j * 0.012 * SR)
                seg = _note(m + shift, min(nb, n - o), 2.5, timbre)
                guitar[o : o + len(seg)] += seg * (0.8 if j == 0 else 0.5)
            seg = _note(28 + (c.bass - 4) % 12 + shift, min(nb, n - at), 1.5, timbre)
            bass[at : at + len(seg)] += seg
            if start + b * beat < drums_from - 1e-6:
                continue
            # a kick on every beat, a snare on 2 and 4
            kick = _note(33, min(int(0.15 * SR), n - at), 25.0)
            drums[at : at + len(kick)] += kick
            if b % 2 == 1:
                snare = rng.standard_normal(min(int(0.12 * SR), n - at)) * np.exp(-30 * np.arange(min(int(0.12 * SR), n - at)) / SR)
                drums[at : at + len(snare)] += 0.6 * snare
        start += length * beat
    if drive > 0 or noise_db is not None:
        guitar = dirty(guitar, noise_db, drive, seed)
    stems = {k: v / (np.abs(v).max() + 1e-9) * 0.5 for k, v in (("guitar", guitar), ("bass", bass), ("drums", drums))}
    return stems, truth


def write_demo(
    folder: str | os.PathLike[str], song: list[tuple[str, list[str]]] | None = None, chart: str | None = None, **kw: Any
) -> dict[str, Any]:
    """Write folder/stems/*.wav, folder/song.wav (the mix) and folder/chart.txt; return their paths and the truth.

    Without `song`, the demo song and its chart (with its capo, its missing repeat and its wrong chord). With a
    `song` and no `chart`, a chart that writes the song exactly, one section per entry."""
    import soundfile as sf

    out = Path(folder)
    (out / "stems").mkdir(parents=True, exist_ok=True)
    stems, truth = render(song or DEMO_SONG, **kw)
    for name, y in stems.items():
        sf.write(out / "stems" / f"{name}.wav", y, SR, subtype="PCM_16")
    mix = sum(stems.values())
    sf.write(out / "song.wav", mix / (np.abs(mix).max() + 1e-9) * 0.8, SR, subtype="PCM_16")
    if chart is None:
        chart = DEMO_CHART if song is None else "".join(f"[{sec}]\n{'  '.join(cs)}\n\n" for sec, cs in song)
    (out / "chart.txt").write_text(chart, encoding="utf-8")
    return {"stems": str(out / "stems"), "song": str(out / "song.wav"), "chart": str(out / "chart.txt"), "truth": truth}
