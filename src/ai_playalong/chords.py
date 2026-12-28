"""Chord names: what notes a name means, moving a name by semitones, and the templates the aligner scores."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.floating]
IntArray = npt.NDArray[np.integer]

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
PITCH = {
    "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6,
    "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
    "H": 11,  # the B of German and Scandinavian charts (their own "B" is B flat, which cannot be told apart)
}  # fmt: skip
ROOT = r"(?:[A-G](?:#|b)?|H)"
# the slash bass may be written in lower case, as some charts do (D/f#)
BASS = r"(?:[A-Ga-g](?:#|b)?|H)"
# tensions written after the quality, as in A7(9), Am(9), E7(#9), C6(9) or G7(13)
TENSIONS = {"b9": 1, "9": 2, "#9": 3, "11": 5, "#11": 6, "b13": 8, "13": 9}

# (suffix pattern, intervals): the first that matches wins, so longer suffixes come first. Besides the usual
# English spellings this reads the ones common in Latin American and European charts: 7M and 7+ for maj7,
# the degree sign for dim, (9) for add9, 4 for sus4.
QUALITIES = [
    (r"^(7M|7\+|maj7|M7|\u0394)", (0, 4, 7, 11)),
    (r"^(m7\(?b5\)?|m7\(?5-\)?|m7-5|\u00f8)", (0, 3, 6, 10)),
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
        mb = re.match(rf"^({BASS})", after)
        if mb and _note(mb.group(1)) is not None:
            bass = _note(mb.group(1))
            rest = before
    intervals: tuple[int, ...] = (0, 4, 7)
    for pattern, iv in QUALITIES:
        if q := re.match(pattern, rest):
            intervals = iv
            rest = rest[q.end() :]
            break
    for t in re.findall(r"(?:^|[(,/ ]|add)([b#]?(?:9|11|13))(?=$|[),/ ])", rest):
        if TENSIONS[t] not in intervals:
            intervals = (*intervals, TENSIONS[t])
    return Chord(s, root, tuple((root + i) % 12 for i in intervals), root if bass is None else bass)


def read_chord(name: str) -> Chord:
    """parse_chord for a name that has to be a chord: anything else is a ValueError."""
    c = parse_chord(name)
    if c is None:
        raise ValueError(f"not a chord: {name!r}")
    return c


def _note(name: str) -> int | None:
    return PITCH.get(name[:1].upper() + name[1:])


def _rename(name: str, pick: Callable[[int], str]) -> str:
    """The chord name with its root and slash bass renamed by pick(pitch class) -> note name; not a chord: unchanged."""
    s = str(name)
    m = re.match(rf"^({ROOT})(.*)$", s)
    if not m or m.group(1) not in PITCH:
        return s

    def bass(b: re.Match[str]) -> str:
        p = _note(b.group(1))
        return b.group(0) if p is None else "/" + pick(p)

    return pick(PITCH[m.group(1)]) + re.sub(rf"/({BASS})", bass, m.group(2), count=1)


def transpose(name: str, semitones: int) -> str:
    """Move a chord name by semitones, the slash bass too: transpose('G6/B', 2) == 'A6/C#'. Not a chord: unchanged."""
    if not semitones:
        return str(name)
    return _rename(name, lambda p: NOTE_NAMES[(p + semitones) % 12])


def template(name: str) -> tuple[Array, int] | tuple[None, None]:
    """The unit chroma vector the aligner compares with the audio, and the bass pitch class it expects."""
    c = parse_chord(name)
    return _template(c) if c else (None, None)


def _template(c: Chord) -> tuple[Array, int]:
    v = np.zeros(12)
    for i, n in enumerate(c.notes):
        v[n] = 1.0 if i < 3 else 0.55  # an extension weighs less than the triad
    # the lowest note sounds strongest (a guitar doubles it, and its overtones land on it): the root, or the
    # slash bass of an inversion, which also keeps G/B (G B D, B loudest) from passing for Bm (B D F#)
    v[c.bass] += 0.25
    return v / np.linalg.norm(v), c.bass


SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# keys written with flats; every other key is written with sharps (F# rather than Gb, D#m rather than Ebm, as
# guitar charts mostly do)
FLAT_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Dm", "Gm", "Cm", "Fm", "Bbm"}


def uses_flats(key: str | None) -> bool:
    """Whether a key (as 'Eb' or 'Cm', any spelling) is written with flats."""
    c = parse_chord(key) if key else None
    if not c:
        return False
    minor = (c.notes[1] - c.root) % 12 == 3
    return FLAT_NAMES[c.root] + ("m" if minor else "") in FLAT_KEYS


def spell(name: str, flats: bool) -> str:
    """The same chord with its root and slash bass written with flats or with sharps: spell('G#m/D#', True) == 'Abm/Eb'."""
    names = FLAT_NAMES if flats else SHARP_NAMES
    return _rename(name, lambda p: names[p])


def variant_of(a: str, b: str) -> bool:
    """Whether two chords are one chord played two ways: the same root and no clash of thirds, so E, Esus2, E6,
    Emaj7 and E/G# are all variants of E, and E and Em are not. Inversions of the same notes count too."""
    ca, cb = parse_chord(a), parse_chord(b)
    if not (ca and cb):
        return False
    if set(ca.notes) == set(cb.notes):
        return True
    if ca.root != cb.root:
        return False
    ta, tb = _third(ca), _third(cb)
    return ta is None or tb is None or ta == tb


def other_third(name: str) -> str | None:
    """The chord with the same root and the other third, as a triad or a seventh chord: 'A' -> 'Am', 'E7' -> 'Em7',
    'F#m7/A' -> 'F#7'. None for a chord with no third to swap, or with both (a sus, a power chord, E7#9)."""
    c = parse_chord(name)
    third = _third(c) if c else None
    if c is None or third is None:
        return None
    seventh = "7" if (c.root + 10) % 12 in c.notes else ""
    return NOTE_NAMES[c.root] + ("m" if third == 4 else "") + seventh


def third_swapped(name: str) -> tuple[str, Array, Array] | None:
    """A chord against itself with the other third: the other chord's name (see `other_third`), the chord's own
    template, and the same template with the weight of its third moved to the other third, so the two differ in
    nothing else. None when `other_third` is."""
    twin = other_third(name)
    if twin is None:
        return None
    c = read_chord(name)
    own, _ = _template(c)
    third = next(n for n in c.notes if (n - c.root) % 12 in (3, 4))
    other = (c.root + 7 - (third - c.root) % 12) % 12
    moved = own.copy()
    moved[[third, other]] = own[[other, third]]
    return twin, own, moved


def _third(c: Chord) -> int | None:
    found = {(n - c.root) % 12 for n in c.notes} & {3, 4}
    return found.pop() if len(found) == 1 else None


# qualities a chart chord is checked against besides the vocabulary: the same root with another quality
VARIANTS = ("", "m", "7", "m7", "maj7", "sus2", "sus4", "dim", "aug", "6", "m6", "add9")


def _penalty(c: Chord) -> float:
    # a richer chord wins only by a margin: without it every major chord comes out as 7 or maj7, and a triad
    # as its own inversion
    return (0.04 if len(c.notes) > 3 else 0.0) + (0.03 if c.bass != c.root else 0.0)


def templates(names: list[str]) -> tuple[Array, IntArray]:
    """The templates and the basses of chord names, one row each. A name that is not a chord is a ValueError."""
    vectors, basses = zip(*(_template(read_chord(n)) for n in names), strict=True)
    return np.array(vectors), np.array(basses)


def candidates(names: list[str]) -> tuple[list[str], Array, IntArray, Array]:
    """Templates, basses and penalties of a list of chord names (unreadable names are left out)."""
    chords = {n: c for n in names if (c := parse_chord(n))}
    vectors, basses = templates(list(chords))
    return list(chords), vectors, basses, np.array([_penalty(c) for c in chords.values()])


def _vocabulary() -> tuple[list[str], Array, IntArray, Array]:
    names = [r + q for r in NOTE_NAMES for q in ("", "m", "7", "m7", "maj7")]
    # first and second inversions of the triads: without them the bass of G/B makes it Bm
    for i, r in enumerate(NOTE_NAMES):
        for q, third in (("", 4), ("m", 3)):
            names += [f"{r}{q}/{NOTE_NAMES[(i + third) % 12]}", f"{r}{q}/{NOTE_NAMES[(i + 7) % 12]}"]
    return candidates(names)


# What the aligner can name on its own, when there is no chart or to say what the audio sounds like instead.
VOCABULARY, VOCABULARY_VECTORS, VOCABULARY_BASS, VOCABULARY_PENALTY = _vocabulary()
