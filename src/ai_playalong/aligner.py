"""Put a chart's chords on the song's timeline, and say where the chart and the audio disagree.

The beats come from the drums, a chroma per beat from the harmonic stems (guitar, piano, other) and the
bass's lowest notes from the bass stem. With a chart, the audio only decides WHEN each of its chords starts:
a Viterbi pass over the chart's positions stays, moves on, skips one, or jumps back to the start of a
section, because charts leave repeats out. A stretch where the chart's chord fits the audio much worse than
the best chord the audio suggests becomes a doubt for a person to settle. Without a chart, the chords are the
ones detected, each with how clear it was.

Chord names here are the ones that SOUND. A capo moves the shapes on the chart up to what sounds; `capo` and
`transpose` say by how much.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .chart import Chart, read_chart
from .chords import NOTE_NAMES, VOCABULARY, VOCABULARY_BASS, VOCABULARY_PENALTY, VOCABULARY_VECTORS, template, transpose

SR = 22050
HOP = 512
STEMS = ("drums", "bass", "vocals", "guitar", "piano", "other")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def load(path: str | os.PathLike, sr: int = SR, offset: float = 0.0, duration: float | None = None) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=True, offset=offset, duration=duration)
    return y


def find_stem(folder: str | os.PathLike, name: str) -> Path | None:
    for ext in AUDIO_EXTENSIONS:
        p = Path(folder) / f"{name}{ext}"
        if p.is_file():
            return p
    return None


def load_parts(source: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Harmony (guitar + piano + other), rhythm (drums, or everything), bass, guitar, and the duration in seconds.

    `source` is a folder of stems named as Demucs names them (guitar is required), or one audio file, which then
    stands for every part."""
    p = Path(source)
    if p.is_file():
        y = load(p)
        return y, y, None, y, len(y) / SR
    if not p.is_dir():
        raise FileNotFoundError(f"no such file or folder: {source}")
    ys = {s: load(f) for s in STEMS if (f := find_stem(p, s))}
    if "guitar" not in ys:
        raise FileNotFoundError(f"no guitar stem in {source} (guitar.wav, guitar.mp3, ...)")
    n = max(len(y) for y in ys.values())

    def pad(y: np.ndarray) -> np.ndarray:
        return np.pad(y, (0, n - len(y)))

    harmony = sum(pad(ys[s]) for s in ("guitar", "piano", "other") if s in ys)
    drums_heard = "drums" in ys and np.sqrt(np.mean(ys["drums"] ** 2)) > 0.01
    rhythm = pad(ys["drums"]) if drums_heard else sum(pad(y) for y in ys.values())
    bass = pad(ys["bass"]) if "bass" in ys else None
    return harmony, rhythm, bass, pad(ys["guitar"]), n / SR


def beat_times(rhythm: np.ndarray, duration: float) -> tuple[np.ndarray, float]:
    import librosa

    tempo, b = librosa.beat.beat_track(y=rhythm, sr=SR, hop_length=HOP, units="time", trim=False)
    b = np.asarray(b, dtype=float)
    if len(b) < 8:  # no pulse: a half-second grid
        b = np.arange(0, duration, 0.5)
    # from 0 to the end, so the timeline covers the whole song
    if b[0] > 0.05:
        b = np.concatenate([[0.0], b])
    if b[-1] < duration - 0.05:
        b = np.concatenate([b, [duration]])
    return b, float(np.atleast_1d(tempo)[0])


def beat_chroma(harmony: np.ndarray, bass: np.ndarray | None, beats: np.ndarray, tuning: float):
    """Median chroma between beats, the bass chroma (or None), and the mean loudness per beat."""
    import librosa

    c = librosa.feature.chroma_cqt(y=harmony, sr=SR, hop_length=HOP, tuning=tuning, bins_per_octave=36)
    cb = None
    if bass is not None:
        cb = librosa.feature.chroma_cqt(
            y=bass, sr=SR, hop_length=HOP, tuning=tuning, fmin=librosa.note_to_hz("E1"), n_octaves=3, bins_per_octave=36
        )
    rms = librosa.feature.rms(y=harmony, hop_length=HOP)[0]
    # one column per interval between consecutive beats, so column i is always beats[i]..beats[i+1] (librosa's
    # sync adds a column when the first beat is not on frame 0, and merges beats that share a frame)
    n = c.shape[1]
    frames = np.clip(librosa.time_to_frames(beats, sr=SR, hop_length=HOP), 0, n - 1)
    spans = [(int(a), max(int(a) + 1, int(b))) for a, b in zip(frames[:-1], frames[1:], strict=True)]

    def per_beat(x: np.ndarray, agg) -> np.ndarray:
        return np.stack([agg(x[:, a:b], axis=1) for a, b in spans], axis=1)

    cs = per_beat(c, np.median)
    bs = per_beat(cb, np.median) if cb is not None else None
    es = per_beat(rms[None, :n], np.mean)[0]
    return cs, bs, es


def score(cs: np.ndarray, bs: np.ndarray | None, vectors: np.ndarray, basses: np.ndarray) -> np.ndarray:
    """How well each chord fits each beat: cosine with its template, plus its bass note in the bass stem."""
    unit = cs / (np.linalg.norm(cs, axis=0, keepdims=True) + 1e-9)
    s = vectors @ unit
    if bs is not None:
        s = s + 0.18 * (bs / (bs.max(axis=0, keepdims=True) + 1e-9))[basses, :]
    return s


def estimate_key(chroma: np.ndarray) -> dict:
    """Krumhansl-Schmuckler: the major or minor key profile that correlates best with the mean chroma."""
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    m = chroma.mean(axis=1)
    ranked = sorted(
        [(np.corrcoef(np.roll(major, r), m)[0, 1], NOTE_NAMES[r]) for r in range(12)]
        + [(np.corrcoef(np.roll(minor, r), m)[0, 1], NOTE_NAMES[r] + "m") for r in range(12)],
        reverse=True,
    )
    return {"name": ranked[0][1], "correlation": round(float(ranked[0][0]), 3), "margin": round(float(ranked[0][0] - ranked[1][0]), 3)}


def viterbi(s: np.ndarray, section_starts: list[int], move_on: float = 0.12, jump_back: float = 0.6, skip: float = 0.9) -> np.ndarray:
    """The chart position at each beat. s: (positions, beats) fit of each position at each beat.

    From position i the next beat stays at i (free), moves to i+1 (`move_on`), skips to i+2 (`skip`), or
    jumps to the start of any section (`jump_back`). It may start at any section's start."""
    n, t_len = s.shape
    neg = -1e9
    d = np.full((n, t_len), neg)
    came = np.zeros((n, t_len), dtype=np.int32)
    starts = np.array(sorted(set(section_starts) | {0}), dtype=np.int32)
    first = np.full(n, neg)
    first[starts] = 0.0
    d[:, 0] = first + s[:, 0]
    idx = np.arange(n)
    for t in range(1, t_len):
        p = d[:, t - 1]
        nxt = np.full(n, neg)
        nxt[1:] = p[:-1] - move_on
        jump2 = np.full(n, neg)
        jump2[2:] = p[:-2] - skip
        best = int(np.argmax(p))
        back = np.full(n, neg)
        back[starts] = p[best] - jump_back
        k = np.argmax(np.vstack([p, nxt, jump2, back]), axis=0)
        d[:, t] = np.choose(k, [p, nxt, jump2, back]) + s[:, t]
        came[:, t] = np.select([k == 1, k == 2, k == 3], [idx - 1, idx - 2, np.full(n, best)], idx)
    path = np.zeros(t_len, dtype=np.int32)
    path[-1] = int(np.argmax(d[:, -1]))
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = came[path[t], t]
    return path


def align(
    source: str | os.PathLike,
    chart: Chart | str | None = None,
    *,
    capo: int | None = None,
    transpose_by: int = 0,
    doubt_below: float = 0.82,
    unclear_below: float = 0.6,
) -> dict:
    """The chords of a song on its timeline.

    source: a folder of stems (see `load_parts`) or one audio file.
    chart: a `Chart`, a chart's text, or None to detect the chords from the audio alone.
    capo: the fret of the capo the chart's shapes assume; None takes the chart's own "Capo N" line, if any.
    transpose_by: semitones more, for a chart written in another key or for a guitar tuned down (-1 a half step).
    doubt_below: with a chart, a stretch whose chord fits worse than this share of the best chord becomes a doubt.
    unclear_below: without a chart, a chord whose clarity is under this becomes a doubt.
    """
    import librosa

    harmony, rhythm, bass, guitar, duration = load_parts(source)
    # the tuning and the key come from the guitar; when separation left it near silent (the guitar went to
    # "other", as with a synthesized or unusual guitar sound), from the whole harmony
    if np.sqrt(np.mean(guitar**2)) < 0.1 * np.sqrt(np.mean(harmony**2)):
        guitar = harmony
    tuning = float(librosa.estimate_tuning(y=guitar, sr=SR))
    beats, bpm = beat_times(rhythm, duration)
    cs, bs, energy = beat_chroma(harmony, bass, beats, tuning)
    n_beats = cs.shape[1]
    starts, ends = beats[:-1], beats[1:]
    silent = energy < max(0.06 * np.percentile(energy, 90), 1e-4)

    detected = score(cs, bs, VOCABULARY_VECTORS, VOCABULARY_BASS) - VOCABULARY_PENALTY[:, None]
    detected_i = detected.argmax(axis=0)
    detected_s = detected.max(axis=0)

    if isinstance(chart, str):
        chart = read_chart(chart)
    shift = ((chart.capo or 0) if (chart and capo is None) else (capo or 0)) + transpose_by
    sequence = [
        (c, transpose(c, shift), sec) for c, sec in (chart.sequence if chart else []) if template(transpose(c, shift))[0] is not None
    ]

    segments: list[dict] = []
    if sequence:
        vectors, basses = zip(*(template(sounds) for _, sounds, _ in sequence), strict=True)
        s = score(cs, bs, np.array(vectors), np.array(basses))
        s[:, silent] = 0.0
        section_starts = [i for i, x in enumerate(sequence) if i == 0 or x[2] != sequence[i - 1][2]]
        path = viterbi(s, section_starts)
        for t in range(n_beats):
            i = int(path[t])
            key = "N" if silent[t] else i
            if segments and segments[-1]["_key"] == key:
                segments[-1]["end"] = float(ends[t])
                segments[-1]["_beats"].append(t)
                continue
            written, sounds, section = sequence[i]
            segments.append(
                {
                    "_key": key,
                    "start": float(starts[t]),
                    "end": float(ends[t]),
                    "chord": "N" if silent[t] else sounds,
                    "chart_chord": None if silent[t] else written,
                    "section": None if silent[t] else section,
                    "position": None if silent[t] else i,
                    "_beats": [t],
                }
            )
        for g in segments:
            ts = g["_beats"]
            if g["chord"] == "N":
                g["confidence"] = None
                continue
            fit = float(np.mean(s[g["position"], ts]))
            best = float(np.mean(detected_s[ts]))
            g["confidence"] = round(max(0.0, min(1.0, fit / (best + 1e-9))), 2)
            g["heard"] = VOCABULARY[int(np.bincount(detected_i[ts], minlength=len(VOCABULARY)).argmax())]
    else:
        # the detected chords, smoothed by a Viterbi pass that prefers to stay
        prob = np.exp(detected * 14)
        prob /= prob.sum(axis=0, keepdims=True)
        states = librosa.sequence.viterbi(prob, librosa.sequence.transition_loop(len(VOCABULARY), 0.8))
        for t in range(n_beats):
            name = "N" if silent[t] else VOCABULARY[int(states[t])]
            if segments and segments[-1]["chord"] == name:
                segments[-1]["end"] = float(ends[t])
                segments[-1]["_beats"].append(t)
                continue
            segments.append(
                {
                    "start": float(starts[t]),
                    "end": float(ends[t]),
                    "chord": name,
                    "chart_chord": None,
                    "section": None,
                    "position": None,
                    "_beats": [t],
                }
            )
        for g in segments:
            if g["chord"] == "N":
                g["confidence"] = None
                continue
            # the margin over the runner-up, mapped to 0..1
            ranked = np.sort(detected[:, g["_beats"]].mean(axis=1))[::-1]
            g["confidence"] = round(float(min(1.0, max(0.0, (ranked[0] - ranked[1]) * 8 + 0.5))), 2)
            g["heard"] = g["chord"]

    # a one-beat silence joins the chord before it
    chords: list[dict] = []
    for g in segments:
        g.pop("_key", None)
        g["beats"] = len(g.pop("_beats"))
        g["start"], g["end"] = round(g["start"], 2), round(g["end"], 2)
        if chords and g["chord"] == "N" and g["beats"] <= 1:
            chords[-1]["end"] = g["end"]
            chords[-1]["beats"] += g["beats"]
            continue
        chords.append(g)

    doubts = []
    for i, g in enumerate(chords):
        if g["confidence"] is None:
            continue
        if sequence and g["confidence"] < doubt_below:
            says = g["chord"] if g["chart_chord"] == g["chord"] else f"{g['chord']} (the {g['chart_chord']} shape)"
            reason = f"the chart says {says}, the audio sounds like {g['heard']}"
        elif not sequence and g["confidence"] < unclear_below:
            reason = "the chord is unclear in the audio"
        else:
            continue
        doubts.append({"index": i, "start": g["start"], "end": g["end"], "expected": g["chord"], "heard": g["heard"], "reason": reason})
    # doubts less than a second apart make one stretch to listen to
    stretches: list[dict] = []
    for d in doubts:
        if stretches and d["start"] - stretches[-1]["end"] < 1.0:
            stretches[-1]["end"] = d["end"]
            stretches[-1]["items"].append(d)
        else:
            stretches.append({"start": d["start"], "end": d["end"], "items": [d]})

    whole = librosa.feature.chroma_cqt(y=guitar, sr=SR, hop_length=4096, tuning=tuning)
    return {
        "duration": round(duration, 2),
        "tuning_cents": round(tuning * 100),
        "key": estimate_key(whole),
        # the drum pulse often comes out doubled (it counted the offbeats): above 150 the half is the tempo
        "bpm": round(bpm / 2 if bpm > 150 else bpm, 1),
        "beats": [round(float(b), 3) for b in beats],
        "chords": chords,
        "doubts": stretches,
        "with_chart": bool(sequence),
        "shift": shift,
        "coverage": round(sum(g["end"] - g["start"] for g in chords if g["chord"] != "N") / max(duration, 1e-9), 3),
    }
