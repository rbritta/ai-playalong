"""The shape of what `align` returns, as types a checker reads and a version a program can test.

`RESULT_VERSION` is the result's `schema_version`. It goes up when a field is removed or renamed, or when what it
holds changes meaning; a new field leaves it alone, so a reader should ignore fields it does not know.
"""

from __future__ import annotations

from typing import TypedDict

RESULT_VERSION = 1


class Key(TypedDict):
    """The key heard. `name` is None (and the numbers too) when the audio gave no key."""

    name: str | None
    correlation: float | None
    margin: float | None
    ambiguous: bool


class ChordSegment(TypedDict):
    """A stretch of the timeline with one chord. `chord` is the chord as it sounds, or "N" for silence, which has
    None in every field from `chart_chord` to `confidence`. The chart fields are None when there is no chart."""

    start: float
    end: float
    chord: str
    chart_chord: str | None
    section: str | None
    position: int | None
    line: int | None
    heard: str | None
    confidence: float | None
    beats: float


class Doubt(TypedDict):
    """One chord to settle by ear. `index` points into `chords`; `margin` is None without a chart."""

    index: int
    start: float
    end: float
    expected: str
    heard: str
    margin: float | None
    reason: str


class DoubtStretch(TypedDict):
    """Doubts less than a second apart: one stretch to listen to."""

    start: float
    end: float
    items: list[Doubt]


class ShiftCheck(TypedDict):
    """The shift, among the twelve, that fits the audio best, and the fit of the one used."""

    best: int
    fit: float
    fit_as_placed: float


class AlignResult(TypedDict):
    """What `align` returns. `capo`, `tuning_offset` and `shift_check` are None without a chart."""

    schema_version: int
    duration: float
    tuning_cents: int
    key: Key
    bpm: float
    beats: list[float]
    chords: list[ChordSegment]
    doubts: list[DoubtStretch]
    with_chart: bool
    capo: int | None
    tuning_offset: int | None
    shift: int
    shift_check: ShiftCheck | None
    advice: list[str]
    coverage: float
