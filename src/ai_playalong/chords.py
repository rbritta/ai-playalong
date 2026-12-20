"""Chord names: what notes a name means, moving a name by semitones, and the templates the aligner scores."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
PITCH = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6,
    "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
}  # fmt: skip
ROOT = r"[A-G](?:#|b)?"

# (suffix pattern, intervals): the first that matches wins, so longer suffixes come first. Besides the usual
# English spellings this reads the ones common in Latin American and European charts: 7M and 7+ for maj7,
# the degree sign for dim, (9) for add9, 4 for sus4.
QUALITIES = [
    (r"^(7M|7\+|maj7|M7|\u0394)", (0, 4, 7, 11)),
    (r"^(m7\(?b5\)?|\u00f8)", (0, 3, 6, 10)),
    (r"^(dim|\u00b0|\u00ba)7?", (0, 3, 6)),
    (r"^(aug|\+|5\+)", (0, 4, 8)),
    (r"^(m\(?7M\)?|m\(?maj7\)?|mM7)", (0, 3, 7, 11)),
    (r"^(m7|min7|-7)", (0, 3, 7, 10)),
    (r"^(m6|min6)", (0, 3, 7, 9)),
    (r"^(m\(?add9\)?|m9)", (0, 3, 7, 2)),
    (r"^(m(?!aj)|min|-)", (0, 3, 7)),
    (r"^sus2", (0, 2, 7)),
    (r"^(7sus4|7\(4\)|7/4)", (0, 5, 7, 10)),
    (r"^(sus4|sus|4|\(4\))", (0, 5, 7)),
    (r"^(add9|\(9\)|\(add9\)|2(?!\d))", (0, 4, 7, 2)),
    (r"^6", (0, 4, 7, 9)),
    (r"^7", (0, 4, 7, 10)),
    (r"^9", (0, 4, 7, 10, 2)),  # the English dominant ninth; charts that write C9 for Cadd9 lose only the 7th's weight
    (r"^5", (0, 7)),
]


@dataclass(frozen=True)
class Chord:
    """A chord name read as pitch classes (0 = C). `notes` starts with the triad; `bass` is the slash note, or the root."""

    name: str
    root: int
    notes: tuple[int, ...]
    bass: int


def parse_chord(name: str) -> Chord | None:
    """'G#m7/B' -> Chord(root=8, notes=(8, 11, 3, 6), bass=11). A name that is not a chord gives None."""
    s = str(name or "").strip()
    m = re.match(rf"^({ROOT})(.*)$", s)
    if not m or m.group(1) not in PITCH:
        return None
    root = PITCH[m.group(1)]
    rest, bass = m.group(2), None
    if "/" in rest:
        before, after = rest.rsplit("/", 1)
        mb = re.match(rf"^({ROOT})", after)
        if mb and mb.group(1) in PITCH:
            bass = PITCH[mb.group(1)]
            rest = before
    intervals = (0, 4, 7)
    for pattern, iv in QUALITIES:
        if re.match(pattern, rest):
            intervals = iv
            break
    return Chord(s, root, tuple((root + i) % 12 for i in intervals), root if bass is None else bass)


def transpose(name: str, semitones: int) -> str:
    """Move a chord name by semitones, the slash bass too: transpose('G6/B', 2) == 'A6/C#'. Not a chord: unchanged."""
    s = str(name)
    m = re.match(rf"^({ROOT})(.*)$", s)
    if not m or m.group(1) not in PITCH or not semitones:
        return s

    def move(note: str) -> str:
        return NOTE_NAMES[(PITCH[note] + semitones) % 12]

    rest = re.sub(rf"/({ROOT})", lambda b: "/" + move(b.group(1)) if b.group(1) in PITCH else b.group(0), m.group(2), count=1)
    return move(m.group(1)) + rest


def template(name: str) -> tuple[np.ndarray, int] | tuple[None, None]:
    """The unit chroma vector the aligner compares with the audio, and the bass pitch class it expects."""
    c = parse_chord(name)
    if not c:
        return None, None
    v = np.zeros(12)
    for i, n in enumerate(c.notes):
        v[n] = 1.0 if i < 3 else 0.55  # an extension weighs less than the triad
    v[c.root] += 0.25
    return v / np.linalg.norm(v), c.bass


def _vocabulary() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    names = [r + q for r in NOTE_NAMES for q in ("", "m", "7", "m7", "maj7")]
    vectors, basses = zip(*(template(n) for n in names), strict=True)
    # a seventh wins only by a margin: without it every major chord comes out as 7 or maj7
    penalty = np.array([0.04 if n.endswith("7") else 0.0 for n in names])
    return names, np.array(vectors), np.array(basses), penalty


# What the aligner can name on its own, when there is no chart or to say what the audio sounds like instead.
VOCABULARY, VOCABULARY_VECTORS, VOCABULARY_BASS, VOCABULARY_PENALTY = _vocabulary()
