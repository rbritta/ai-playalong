"""Put a chart's chords on the song's timeline, and say where the chart and the audio disagree.

The beats come from the drums (and the other instruments where the drums are silent), with gaps filled at the
song's own beat; each beat is split in two, so a beat tracker that locks on half the tempo or on the off-beats
still puts chord changes in the right place. A chroma per half beat comes from the harmonic stems (guitar,
piano, other), and the lowest notes from the bass stem.

With a chart, the audio only decides WHEN each of its chords starts: a Viterbi pass over the chart's positions
stays, moves on, skips one, or, at the end of a section, jumps back to the start of any section, because charts
leave repeats out. Each stretch is then checked against the chord the audio sounds like most (the chart's own
chord, the vocabulary, and the other qualities on the chart chord's root); when another chord fits clearly
better, the stretch becomes a doubt for a person to settle. The chart is also tried in the other eleven keys,
to catch a forgotten capo. Without a chart, the chords are the ones detected, each with how clear it was.

Chord names here are the ones that SOUND. A capo moves the shapes on the chart up to what sounds; `capo` and
`transpose_by` say by how much.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import numpy as np

from .chart import Chart, Slot, read_chart, read_chart_file, tuning_offset
from .chords import (
    NOTE_NAMES,
    VARIANTS,
    VOCABULARY,
    VOCABULARY_BASS,
    VOCABULARY_PENALTY,
    VOCABULARY_VECTORS,
    Array,
    IntArray,
    candidates,
    parse_chord,
    read_chord,
    spell,
    templates,
    third_swapped,
    transpose,
    uses_flats,
    variant_of,
)
from .result import RESULT_VERSION, AlignResult, ChordSegment, Doubt, DoubtStretch, Key, ShiftCheck

BoolArray = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]

SR = 22050
HOP = 512
STEMS = ("drums", "bass", "vocals", "guitar", "piano", "other")
# what soundfile (libsndfile) decodes; anything else is converted first, e.g. ffmpeg -i song.m4a song.wav
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
MIN_SECONDS = 2.0
BINS = 36  # constant-Q bins per octave: three per semitone
# a chord the chart leaves out is looked for in runs of at least RUN_BEATS beats inside a stretch, where another chord
# must win by RUN_MARGIN times the doubt margin: a whole bar, clearly, so a fill or a passing chord does not count
RUN_BEATS = 4
RUN_MARGIN = 3.0
# a chord that fits better than the chart's on the plain chroma must also fit better on the soft one, by this share
# of the doubt margin
SOFT_SHARE = 0.5


def _in_bins(tuning: float) -> float:
    # librosa measures the tuning in fractions of a semitone and the CQT takes it in fractions of its own bin
    return tuning * BINS / 12


def load(path: str | os.PathLike[str], sr: int = SR) -> Array:
    """Mono audio at `sr`. A file no decoder can read is a ValueError that names it."""
    import warnings

    import librosa

    try:
        with warnings.catch_warnings():
            # librosa warns before it falls back from soundfile to audioread; the error below says it better
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", FutureWarning)
            y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as e:  # noqa: BLE001 - soundfile, audioread and ffmpeg each raise their own
        if isinstance(e, FileNotFoundError):
            raise
        hint = "" if Path(path).suffix.lower() in AUDIO_EXTENSIONS else " (WAV, MP3, FLAC and OGG are read; convert other formats first)"
        raise ValueError(f"cannot read audio from {path}: {str(e) or type(e).__name__}{hint}") from e
    return np.asarray(y)


def find_stem(folder: str | os.PathLike[str], name: str) -> Path | None:
    """The stem file of that name (any case: guitar.WAV counts); with several formats in the folder, the newest, as
    an old separation can be left behind."""
    want = {f"{name}{ext}".lower() for ext in AUDIO_EXTENSIONS}
    found = [p for p in Path(folder).iterdir() if p.name.lower() in want and p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


class Parts(TypedDict):
    """What `load_parts` returns."""

    harmony: Array
    drums: Array | None
    band: Array
    bass: Array | None
    guitar: Array
    duration: float


def load_parts(source: str | os.PathLike[str]) -> Parts:
    """The parts the aligner listens to: harmony (guitar + piano + other), drums (or None), the rest of the band,
    bass (or None), guitar, and the duration in seconds.

    `source` is a folder of stems named as Demucs names them (guitar is required), or one audio file, which then
    stands for every part."""
    p = Path(source)
    if p.is_file():
        y = load(p)
        return {"harmony": y, "drums": None, "band": y, "bass": None, "guitar": y, "duration": len(y) / SR}
    if not p.is_dir():
        raise FileNotFoundError(f"no such file or folder: {source}")
    ys = {s: load(f) for s in STEMS if (f := find_stem(p, s))}
    if "guitar" not in ys:
        raise FileNotFoundError(f"no guitar stem in {source} (guitar.wav, guitar.mp3, ...)")
    n = max(len(y) for y in ys.values())

    def pad(y: Array) -> Array:
        return np.pad(y, (0, n - len(y)))

    drums = pad(ys["drums"]) if "drums" in ys and np.sqrt(np.mean(ys["drums"] ** 2)) > 0.01 else None
    return {
        "harmony": _mix([pad(ys[s]) for s in ("guitar", "piano", "other") if s in ys]),
        "drums": drums,
        "band": _mix([pad(y) for s, y in ys.items() if s != "drums"]),
        "bass": pad(ys["bass"]) if "bass" in ys else None,
        "guitar": pad(ys["guitar"]),
        "duration": n / SR,
    }


def _mix(ys: list[Array]) -> Array:
    return sum(ys[1:], start=ys[0])


def beat_times(drums: Array | None, band: Array, duration: float) -> tuple[Array, float]:
    """Beat times from 0 to the end of the song, and the tempo in BPM.

    The onsets of the drums lead; the rest of the band's count too, so a stretch without drums still has a pulse.
    Any gap longer than 1.5 beats (an intro without drums, a break, the end) is filled at the median beat."""
    import librosa

    def env(y: Array) -> Array:
        o = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        return np.asarray(o / (np.max(o) + 1e-9))

    onsets = env(band) if drums is None else env(drums) + 0.5 * env(band)
    _, b = librosa.beat.beat_track(onset_envelope=onsets, sr=SR, hop_length=HOP, units="time", trim=False)
    b = np.asarray(b, dtype=float)
    b = b[(b > 0.05) & (b < duration - 0.05)]
    period = float(np.median(np.diff(b))) if len(b) >= 8 else 0.5  # no pulse: a half-second grid
    grid = [0.0]
    for t in [*b, duration]:
        gap = t - grid[-1]
        if gap > 1.5 * period:
            k = int(round(gap / period))
            grid += list(grid[-1] + gap * np.arange(1, k) / k)
        grid.append(float(t))
    # the tempo from the mean of the regular intervals: each beat time is rounded to a 23 ms frame, and the median
    # of rounded intervals would be off by up to a frame (99.4 for 100 BPM); their mean is not
    steps = np.diff(b)
    regular = steps[(steps > 0.8 * period) & (steps < 1.2 * period)] if len(b) >= 8 else np.array([period])
    pulse = 60.0 / float(regular.mean())
    # the drum pulse often comes out doubled (it counted the off-beats): above 150 the half is the tempo. The beats
    # stay on the pulse, which only makes the grid the chords change on finer
    return np.array(grid), round(pulse / 2 if pulse > 150 else pulse, 1)


def split(beats: Array, parts: int) -> Array:
    """Each beat interval cut into `parts` equal ones."""
    if parts <= 1:
        return beats
    steps = np.arange(parts) / parts
    inner = (beats[:-1, None] + np.diff(beats)[:, None] * steps[None, :]).ravel()
    return np.concatenate([inner, beats[-1:]])


def unit_chroma(harmony: Array, bass: Array | None, grid: Array, tuning: float) -> tuple[Array, Array, Array | None, Array]:
    """Median chroma between consecutive grid times, the same from the square root of the spectrum (the soft
    chroma), the bass chroma (or None), and the mean loudness, one column each."""
    import librosa

    spectrum = np.abs(librosa.cqt(harmony, sr=SR, hop_length=HOP, n_bins=7 * BINS, bins_per_octave=BINS, tuning=_in_bins(tuning)))
    c = librosa.feature.chroma_cqt(C=spectrum, sr=SR, hop_length=HOP, bins_per_octave=BINS)
    soft = librosa.feature.chroma_cqt(C=np.sqrt(spectrum), sr=SR, hop_length=HOP, bins_per_octave=BINS)
    cb = None
    if bass is not None:
        cb = librosa.feature.chroma_cqt(
            y=bass, sr=SR, hop_length=HOP, tuning=_in_bins(tuning), fmin=librosa.note_to_hz("E1"), n_octaves=3, bins_per_octave=BINS
        )
    rms = librosa.feature.rms(y=harmony, hop_length=HOP)[0]
    # column i is always grid[i]..grid[i+1] (librosa's sync adds a column when the first time is not on frame 0,
    # and merges times that share a frame)
    n = c.shape[1]
    frames = np.clip(librosa.time_to_frames(grid, sr=SR, hop_length=HOP), 0, n - 1)
    spans = [(int(a), max(int(a) + 1, int(b))) for a, b in zip(frames[:-1], frames[1:], strict=True)]

    def per_unit(x: Array, agg: Callable[..., Array]) -> Array:
        return np.stack([agg(x[:, a:b], axis=1) for a, b in spans], axis=1)

    quiet = per_unit(rms[None, :n], np.mean)[0]
    return per_unit(c, np.median), per_unit(soft, np.median), (per_unit(cb, np.median) if cb is not None else None), quiet


def score(cs: Array, bs: Array | None, vectors: Array, basses: IntArray) -> Array:
    """How well each chord fits each column: cosine with its template, plus up to 0.18 when its bass note sounds in the bass stem."""
    unit = cs / (np.linalg.norm(cs, axis=0, keepdims=True) + 1e-9)
    s = vectors @ unit
    if bs is not None:
        s = s + 0.18 * (bs / (bs.max(axis=0, keepdims=True) + 1e-9))[basses, :]
    return s


def estimate_key(chroma: Array) -> Key:
    """Krumhansl-Schmuckler: the major or minor key profile that correlates best with the mean chroma.

    `ambiguous` when the runner-up (often the relative key) is within 0.05."""
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    m = chroma.mean(axis=1)
    if not np.isfinite(m).all() or np.ptp(m) < 1e-9:
        return {"name": None, "correlation": None, "margin": None, "ambiguous": True}
    ranked = sorted(
        [(np.corrcoef(np.roll(major, r), m)[0, 1], NOTE_NAMES[r]) for r in range(12)]
        + [(np.corrcoef(np.roll(minor, r), m)[0, 1], NOTE_NAMES[r] + "m") for r in range(12)],
        reverse=True,
    )
    margin = float(ranked[0][0] - ranked[1][0])
    return {"name": ranked[0][1], "correlation": round(float(ranked[0][0]), 3), "margin": round(margin, 3), "ambiguous": margin < 0.05}


def viterbi(
    s: Array,
    section_starts: list[int],
    line_starts: list[int] | None = None,
    min_units: int = 2,
    move_on: float = 0.12,
    skip: float = 0.9,
    jump_back: float = 0.6,
    jump_line: float = 1.2,
    jump_mid: float = 3.0,
) -> IntArray:
    """The chart position at each column. s: (positions, columns) fit of each position at each column.

    A position lasts at least `min_units` columns (a beat), so the path cannot rush through the rest of a section
    in slivers to dodge a chord the chart gets wrong. Then it stays (free), moves to the next position
    (`move_on`) or skips one (`skip`). From the last position of a section it may jump to the start of any
    section (`jump_back`): charts write a section once and the song plays it again. From the end of a chart line
    it may jump to the start of any line (`jump_line`): a tag, a repeat the recording leaves out, a song that
    starts mid-section. From anywhere else, a jump to a section's start costs `jump_mid`, so a chord the chart
    gets wrong is not explained away by a section that happens to start with the right one. The path starts at a
    section's start, or at a line's start for `jump_back`."""
    n, t_len = s.shape
    neg = -1e9
    starts = np.array(sorted(set(section_starts) | {0}), dtype=np.int32)
    lines = np.array(sorted(set(line_starts or []) | set(starts.tolist())), dtype=np.int32)
    ends = np.array(sorted({i - 1 for i in starts if i > 0} | {n - 1}), dtype=np.int32)
    line_ends = np.array(sorted({i - 1 for i in lines if i > 0} | {n - 1}), dtype=np.int32)
    m = max(1, int(min_units))
    # state k * n + i: position i, its (k + 1)-th column; the last stage (k = m - 1) holds every column after
    d = np.full(m * n, neg)
    d[lines] = -jump_back
    d[starts] = 0.0
    d[:n] += s[:, 0]
    came = np.zeros((m * n, t_len), dtype=np.int32)
    idx = np.arange(m * n)
    last = (m - 1) * n
    for t in range(1, t_len):
        done = d[last:]  # positions that have lasted long enough to be left
        enter = np.full(n, neg)
        src = np.full(n, -1)
        enter[1:], src[1:] = done[:-1] - move_on, np.arange(n - 1)
        if n > 2:
            better = done[:-2] - skip > enter[2:]
            enter[2:][better], src[2:][better] = done[:-2][better] - skip, np.arange(n - 2)[better]
        for targets, sources, cost in ((starts, ends, jump_back), (lines, line_ends, jump_line), (starts, np.arange(n), jump_mid)):
            k = int(sources[np.argmax(done[sources])])
            better = done[k] - cost > enter[targets]
            enter[targets[better]], src[targets[better]] = done[k] - cost, k
        new = np.full(m * n, neg)
        new[:n] = enter
        came[:n, t] = last + src
        for k in range(1, m):
            new[k * n : (k + 1) * n] = d[(k - 1) * n : k * n]
            came[k * n : (k + 1) * n, t] = idx[(k - 1) * n : k * n]
        stay = d[last:] > new[last:]
        new[last:][stay] = d[last:][stay]
        came[last:, t][stay] = idx[last:][stay]
        new += np.tile(s[:, t], m)
        d = new
    state = int(np.argmax(d))
    path = np.zeros(t_len, dtype=np.int32)
    for t in range(t_len - 1, -1, -1):
        path[t] = state % n
        state = came[state, t]
    return path


def _read(chart: Chart | str | os.PathLike[str] | None) -> Chart | None:
    if chart is None or isinstance(chart, Chart):
        return chart
    if isinstance(chart, os.PathLike):
        return read_chart_file(chart)
    return read_chart(chart)


@dataclass
class _Heard:
    """What was measured on the audio: one column per grid interval (`per_beat` of them to a beat)."""

    duration: float
    guitar: Array  # where the tuning and the key are measured
    tuning: float
    beats: Array
    bpm: float
    starts: Array
    ends: Array
    chroma: Array
    soft: Array
    bass: Array | None
    silent: BoolArray
    per_beat: int


@dataclass
class _Placed:
    """A chart moved to where it sounds. slots: (position in chart.sequence, slot, the chord as it sounds)."""

    slots: list[tuple[int, Slot, str]]
    capo: int
    tuned: int
    shift: int


@dataclass
class _Found:
    """A doubt on a stretch, or on a run inside it: what the audio sounds like, and by how much it fits better."""

    heard: str
    margin: float
    start: float
    end: float


@dataclass
class _Stretch:
    """A run of columns with one chord; `chord` is "N" for silence. `slot` indexes `_Placed.slots`."""

    start: float
    end: float
    chord: str
    units: list[int]
    slot: int | None = None
    chart_chord: str | None = None
    section: str | None = None
    position: int | None = None
    line: int | None = None
    heard: str | None = None
    confidence: float | None = None
    found: _Found | None = None
    beats: float = 0.0


def align(
    source: str | os.PathLike[str],
    chart: Chart | str | os.PathLike[str] | None = None,
    *,
    capo: int | None = None,
    transpose_by: int = 0,
    doubt_margin: float = 0.1,
    third_margin: float = 0.04,
    unclear_below: float = 0.25,
    subdivide: int = 2,
) -> AlignResult:
    """The chords of a song on its timeline (the fields are in `ai_playalong.result`).

    source: a folder of stems (see `load_parts`) or one audio file.
    chart: a `Chart`, a chart's text (a `str`), a chart file (a `Path`), or None to detect the chords from the audio.
    capo: the fret of the capo the chart's shapes assume; None takes the chart's own "Capo N" line, if any.
    transpose_by: semitones added to the capo and to the chart's own tuning line (see `tuning_offset`): for a chart
        written in another key, or a guitar tuned down that the chart does not mention (-1 for a half step).
    doubt_margin: with a chart, a stretch becomes a doubt when another chord fits it better by at least this much
        (on average over the stretch; the fit of a chord is between 0 and about 1.2). A variant of the chart's chord
        (Esus2, E6, Emaj7, E/G# for E) is never a doubt: guitarists color chords that way.
    third_margin: a stretch is also a doubt when its chord with the other third (A for Am) fits better by at least
        this much on the soft chroma, where the margins are smaller. Both margins were set on the calibration split
        of the benchmark (see benchmarks/README.md).
    unclear_below: without a chart, a chord whose clarity (its `confidence`) is under this becomes a doubt.
    subdivide: columns per beat; chord changes land on these.

    Raises ValueError for audio that is silent, shorter than two seconds or unreadable, for a chart with no chord it
    can read, and for capo or transpose_by without a chart.
    """
    sheet = _read(chart)
    if sheet is None and (capo is not None or transpose_by):
        raise ValueError("capo and transpose_by move a chart's chords: they need a chart")
    if sheet is not None and not sheet.sequence:
        hint = " (a str is the chart's text; pass a Path to read a file)" if isinstance(chart, str) and _is_file(chart) else ""
        raise ValueError("no chord could be read from the chart" + hint)
    heard = _listen(source, subdivide)
    placed = _place(sheet, capo, transpose_by) if sheet is not None else None

    shift_check: ShiftCheck | None = None
    advice: list[str] = []
    if placed is not None:
        stretches, shift_check, advice = _follow_chart(heard, placed, doubt_margin, third_margin)
    else:
        stretches = _detect(heard)
    stretches = _join_short_silences(stretches, heard.per_beat)
    key = _key_heard(heard)
    doubts = _spell_and_doubt(stretches, uses_flats(key["name"]), placed, unclear_below)
    return {
        "schema_version": RESULT_VERSION,
        "duration": round(heard.duration, 2),
        "tuning_cents": round(heard.tuning * 100),
        "key": key,
        "bpm": heard.bpm,
        "beats": [round(float(b), 3) for b in heard.beats],
        "chords": [_segment(g) for g in stretches],
        "doubts": _group(doubts),
        "with_chart": placed is not None,
        "capo": placed.capo if placed is not None else None,
        "tuning_offset": placed.tuned if placed is not None else None,
        "shift": placed.shift if placed is not None else 0,
        "shift_check": shift_check,
        "advice": advice,
        "coverage": round(sum(g.end - g.start for g in stretches if g.chord != "N") / max(heard.duration, 1e-9), 3),
    }


def _listen(source: str | os.PathLike[str], subdivide: int) -> _Heard:
    """Load the audio and measure what the rest works on: tuning, beats, and a chroma per grid interval."""
    import librosa

    parts = load_parts(source)
    duration, harmony, guitar = parts["duration"], parts["harmony"], parts["guitar"]
    if duration < MIN_SECONDS:
        raise ValueError(f"the audio is {duration:.1f} s long; it needs at least {MIN_SECONDS:.0f} s")
    if np.abs(harmony).max() < 1e-4:
        raise ValueError("the audio is silent")
    # the tuning and the key come from the guitar; when separation left it near silent (the guitar went to
    # "other", as with a synthesized or unusual guitar sound), from the whole harmony
    if np.sqrt(np.mean(guitar**2)) < 0.1 * np.sqrt(np.mean(harmony**2)):
        guitar = harmony
    tuning = float(librosa.estimate_tuning(y=guitar, sr=SR))
    beats, bpm = beat_times(parts["drums"], parts["band"], duration)
    per_beat = max(1, int(subdivide))
    grid = split(beats, per_beat)
    cs, soft, bs, energy = unit_chroma(harmony, parts["bass"], grid, tuning)
    silent: BoolArray = energy < cast(float, max(0.06 * np.percentile(energy, 90), 1e-4))
    return _Heard(duration, guitar, tuning, beats, bpm, grid[:-1], grid[1:], cs, soft, bs, silent, per_beat)


def _place(chart: Chart, capo: int | None, transpose_by: int) -> _Placed:
    """Move the chart's shapes to what sounds: its capo (or the one given), its tuning line, and transpose_by."""
    capo_used = (chart.capo or 0) if capo is None else capo
    tuned = tuning_offset(chart.tuning) or 0
    shift = capo_used + tuned + transpose_by
    # a chord no template reads is left out
    moved = [(i, sl, transpose(sl.chord, shift)) for i, sl in enumerate(chart.sequence)]
    slots = [(i, sl, sounds) for i, sl, sounds in moved if parse_chord(sounds) is not None]
    if not slots:
        raise ValueError("none of the chart's chords could be read: " + " ".join(sl.chord for sl in chart.sequence[:8]))
    return _Placed(slots, capo_used, tuned, shift)


def _follow_chart(heard: _Heard, placed: _Placed, doubt_margin: float, third_margin: float) -> tuple[list[_Stretch], ShiftCheck, list[str]]:
    """The chart's chords on the timeline, each stretch checked against what the audio sounds like, and the check
    of the other eleven keys."""
    slots = placed.slots
    vectors, basses = templates([sounds for _, _, sounds in slots])
    section_starts = [k for k, (_, sl, _) in enumerate(slots) if k == 0 or sl.section != slots[k - 1][1].section]
    line_starts = [k for k, (_, sl, _) in enumerate(slots) if k and sl.line is not None and sl.line != slots[k - 1][1].line]

    def fit_path(vs: Array, bx: IntArray) -> tuple[Array, IntArray, float]:
        s = score(heard.chroma, heard.bass, vs, bx)
        s[:, heard.silent] = 0.0
        # a beat weighs the same against the transition costs however many columns it is split into
        path = viterbi(s / heard.per_beat, section_starts, line_starts, min_units=heard.per_beat)
        sounding = ~heard.silent
        mean_fit = float(s[path, np.arange(len(path))][sounding].mean()) if sounding.any() else 0.0
        return s, path, mean_fit

    s, path, used_fit = fit_path(vectors, basses)
    # the same chart in the other eleven keys: a capo left out of the chart shows up as another key fitting better
    by_shift = {0: used_fit}
    for k in range(-5, 7):
        if k:
            by_shift[k] = fit_path(np.roll(vectors, k, axis=1), (basses + k) % 12)[2]
    best_k = max(by_shift, key=lambda k: by_shift[k])
    shift_check: ShiftCheck = {"best": placed.shift + best_k, "fit": round(by_shift[best_k], 3), "fit_as_placed": round(used_fit, 3)}
    advice = []
    if best_k and by_shift[best_k] - used_fit >= 0.05:
        # chroma has no octave: -5 is also +7, so the capo that would explain it is taken modulo 12
        hint = (placed.capo + best_k) % 12
        advice.append(
            f"the chart fits the audio better {best_k:+d} semitone{'s' if abs(best_k) != 1 else ''} from where it was placed"
            + (f" (capo {hint}?)" if hint else " (no capo?)")
        )

    stretches: list[_Stretch] = []
    for t in range(len(path)):
        i = None if heard.silent[t] else int(path[t])
        if stretches and stretches[-1].slot == i:
            stretches[-1].end = float(heard.ends[t])
            stretches[-1].units.append(t)
        elif i is None:
            stretches.append(_Stretch(float(heard.starts[t]), float(heard.ends[t]), "N", [t]))
        else:
            position, sl, sounds = slots[i]
            stretches.append(
                _Stretch(float(heard.starts[t]), float(heard.ends[t]), sounds, [t], i, sl.chord, sl.section, position, sl.line)
            )
    for g in stretches:
        if g.slot is not None:
            _check(g, s[g.slot, g.units], heard, doubt_margin, third_margin)
    return stretches, shift_check, advice


def _check(g: _Stretch, fits: Array, heard: _Heard, doubt_margin: float, third_margin: float) -> None:
    """Set what a chart stretch sounds like, its confidence, and the doubt on it, if any. fits: the chart chord's
    fit at each of its columns."""
    ts = g.units
    fit = float(np.mean(fits))
    # what the audio sounds like most: the chart's chord itself, the vocabulary, and the chart chord's root
    # with the other qualities (so C played where the chart says Cm is heard as C)
    root = NOTE_NAMES[read_chord(g.chord).root]
    names, vs, bx, pen = candidates([g.chord, *VOCABULARY, *(root + q for q in VARIANTS)])
    pen[0] = 0.0
    bass = None if heard.bass is None else heard.bass[:, ts]
    here = score(heard.chroma[:, ts], bass, vs, bx) - pen[:, None]
    mean = here.mean(axis=1)
    j = int(np.argmax(mean))
    g.heard = names[j]
    g.confidence = round(max(0.0, min(1.0, fit / (float(mean[j]) + 1e-9))), 2)
    gain = float(mean[j]) - fit
    # a variant of the chart's chord (Esus2 or E/G# for E) is how it was played, not a doubt
    if gain >= doubt_margin and not variant_of(names[j], g.chord):
        # the soft chroma has to agree, by half the margin: it hears the quiet notes the plain one loses under
        # the loud ones, and a chord that wins on the loud notes alone is often a wrong guess
        soft = score(heard.soft[:, ts], bass, vs[[0, j]], bx[[0, j]]).mean(axis=1) - pen[[0, j]]
        if float(soft[1] - soft[0]) >= SOFT_SHARE * doubt_margin:
            g.found = _Found(names[j], round(gain, 3), g.start, g.end)
            return
    # the third on its own: the same chord with its other third, on the soft chroma, at a margin of its own. A
    # third is the quietest note of a strummed chord, and the plain chroma seldom gives it the margin above
    swapped = third_swapped(g.chord)
    if swapped is not None:
        both = score(heard.soft[:, ts], None, np.array([swapped[1], swapped[2]]), np.array([0, 0])).mean(axis=1)
        if float(both[1] - both[0]) >= third_margin:
            g.found = _Found(swapped[0], round(float(both[1] - both[0]), 3), g.start, g.end)
            return
    # a chord the chart leaves out is held by the chord before it, and the stretch's mean hides it: look for
    # a bar or more inside the stretch that another chord takes clearly
    other = [k for k, n in enumerate(names) if k and not variant_of(n, g.chord)]
    run = _strongest_run(here[other] - here[0], RUN_MARGIN * doubt_margin, RUN_BEATS * heard.per_beat)
    if run:
        k, a, b, run_gain = run
        g.found = _Found(names[other[k]], round(run_gain, 3), float(heard.starts[ts[a]]), float(heard.ends[ts[b - 1]]))


def _detect(heard: _Heard) -> list[_Stretch]:
    """Without a chart: the vocabulary's chords, smoothed by a Viterbi pass that prefers to stay, each with how
    clear it was."""
    import librosa

    detected = score(heard.chroma, heard.bass, VOCABULARY_VECTORS, VOCABULARY_BASS) - VOCABULARY_PENALTY[:, None]
    prob = np.exp(detected * 14)
    prob /= prob.sum(axis=0, keepdims=True)
    states = librosa.sequence.viterbi(prob, librosa.sequence.transition_loop(len(VOCABULARY), 0.8))
    stretches: list[_Stretch] = []
    for t in range(prob.shape[1]):
        name = "N" if heard.silent[t] else VOCABULARY[int(states[t])]
        if stretches and stretches[-1].chord == name:
            stretches[-1].end = float(heard.ends[t])
            stretches[-1].units.append(t)
        else:
            stretches.append(_Stretch(float(heard.starts[t]), float(heard.ends[t]), name, [t]))
    for g in stretches:
        if g.chord == "N":
            continue
        # clarity: the margin over the best chord that is not a variant of it (E7 or E/G# for E); 0.1 or more is 1
        mean = detected[:, g.units].mean(axis=1)
        order = np.argsort(mean)[::-1]
        top = VOCABULARY[int(order[0])]
        runner = next((float(mean[k]) for k in order[1:] if not variant_of(VOCABULARY[int(k)], top)), float(mean[order[1]]))
        g.confidence = round(float(min(1.0, max(0.0, (float(mean[order[0]]) - runner) / 0.1))), 2)
        g.heard = g.chord
    return stretches


def _join_short_silences(stretches: list[_Stretch], per_beat: int) -> list[_Stretch]:
    """Round the times and count the beats; a silence of one beat or less joins the chord before it."""
    out: list[_Stretch] = []
    for g in stretches:
        units = len(g.units)
        g.beats = round(units / per_beat, 2)
        g.start, g.end = round(g.start, 2), round(g.end, 2)
        if out and g.chord == "N" and units <= per_beat:
            out[-1].end = g.end
            out[-1].beats = round(out[-1].beats + g.beats, 2)
            continue
        out.append(g)
    return out


def _key_heard(heard: _Heard) -> Key:
    """The key of the guitar, its name spelled as that key is written."""
    import librosa

    chroma = librosa.feature.chroma_cqt(y=heard.guitar, sr=SR, hop_length=4096, tuning=_in_bins(heard.tuning), bins_per_octave=BINS)
    key = estimate_key(chroma)
    if key["name"]:
        key["name"] = spell(key["name"], uses_flats(key["name"]))
    return key


def _spell_and_doubt(stretches: list[_Stretch], flats: bool, placed: _Placed | None, unclear_below: float) -> list[Doubt]:
    """Spell every chord as the key heard is written (sharps or flats), and list the doubts: with a chart, the
    stretches where another chord was found; without one, the unclear chords."""
    doubts: list[Doubt] = []
    for i, g in enumerate(stretches):
        if g.chord == "N" or g.heard is None or g.confidence is None:
            continue
        # a chart chord that is not moved keeps the chart's spelling; a moved one, and what the audio sounds like,
        # are spelled as the key heard is written (a chart's own key line may name the shapes or the sound)
        if placed is None or placed.shift:
            g.chord = spell(g.chord, flats)
        g.heard = spell(g.heard, flats)
        margin: float | None
        if placed is not None:
            if g.found is None:
                continue
            heard = spell(g.found.heard, flats)
            says = f"{g.chord} (the {g.chart_chord} shape)" if placed.shift else g.chord
            reason = f"the chart says {says}, the audio sounds like {heard}"
            start, end, margin = round(g.found.start, 2), round(g.found.end, 2), g.found.margin
        elif g.confidence < unclear_below:
            reason = "the chord is unclear in the audio"
            start, end, heard, margin = g.start, g.end, g.heard, None
        else:
            continue
        doubts.append({"index": i, "start": start, "end": end, "expected": g.chord, "heard": heard, "margin": margin, "reason": reason})
    return doubts


def _group(doubts: list[Doubt]) -> list[DoubtStretch]:
    """Doubts less than a second apart make one stretch to listen to."""
    stretches: list[DoubtStretch] = []
    for d in doubts:
        if stretches and d["start"] - stretches[-1]["end"] < 1.0:
            stretches[-1]["end"] = d["end"]
            stretches[-1]["items"].append(d)
        else:
            stretches.append({"start": d["start"], "end": d["end"], "items": [d]})
    return stretches


def _segment(g: _Stretch) -> ChordSegment:
    return {
        "start": g.start,
        "end": g.end,
        "chord": g.chord,
        "chart_chord": g.chart_chord,
        "section": g.section,
        "position": g.position,
        "line": g.line,
        "heard": g.heard,
        "confidence": g.confidence,
        "beats": g.beats,
    }


def _strongest_run(gains: Array, need: float, min_units: int) -> tuple[int, int, int, float] | None:
    """The run of at least `min_units` columns, and the row, where gains (rows, columns) average `need` or more with
    the most to spare: (row, first column, end column, mean gain), or None."""
    n = gains.shape[1]
    if n < min_units or not len(gains):
        return None
    excess = gains - need
    prefix = np.concatenate([np.zeros((len(gains), 1)), np.cumsum(excess, axis=1)], axis=1)
    lowest = np.minimum.accumulate(prefix[:, : n - min_units + 1], axis=1)
    total = prefix[:, min_units:] - lowest  # the best run of each row ending at column i + min_units
    k, i = np.unravel_index(int(np.argmax(total)), total.shape)
    if total[k, i] <= 0:
        return None
    b = int(i) + min_units
    a = int(np.argmin(prefix[k, : int(i) + 1]))
    return int(k), a, b, float(gains[k, a:b].mean())


def _is_file(text: str) -> bool:
    try:
        return "\n" not in text and Path(text).is_file()
    except (OSError, ValueError):
        return False
