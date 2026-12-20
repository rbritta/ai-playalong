"""Read a chord chart as plain text: the chords in the order they are played, by section.

It reads charts the way chord sites and songbooks write them: chord lines above the lyrics, sections in
brackets ("[Chorus]") or as a label ("Verse 2:", or any word and a colon above a chord line), "(2x)" or "x2"
at the end of a line or of a section's name, "Key: E", "Capo 2", bar lines and beat slashes ("| G / / / |"),
tablature, which is skipped, and ChordPro (chords inline in brackets, {start_of_chorus}, {key}, {capo}). It
needs no network and no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import NamedTuple

from .chords import ROOT, transpose

_CHORD = re.compile(rf"^{ROOT}(?:m(?!a)|maj|min|dim|aug|sus|add|M|\u00ba|\u00b0|\u00f8|\u0394|\+|-|\d|\(|\)|b|#|/(?:{ROOT})?)*$")
_NO_CHORD = re.compile(r"^n\.?c\.?$", re.I)
_BEAT_MARK = re.compile(r"^[/.%:|\-]+$")
_REPEAT_IN_LINE = re.compile(r"\(\s*\d+\s*x\s*\)|\(\s*x\s*\d+\s*\)|\b\d+\s*x\b|\bx\s*\d+\b", re.I)
_REPEAT_AT_END = re.compile(r"\(?\s*(?:(\d+)\s*x|x\s*(\d+))\s*\)?\s*$", re.I)
# section names in English; a label in another language is a section when a chord line follows it
_SECTION_WORDS = (
    "intro|introduction|verse|pre-?chorus|chorus|refrain|bridge|solo|instrumental|interlude|riff|hook|break|outro|ending|coda|tag|part"
)
_BRACKET = re.compile(r"^\[([^\]]{1,40})\]\s*(.*)$")
_REPEAT_TAIL = r"(?:\s*\(?\s*(?:(\d+)\s*x|x\s*(\d+))\s*\)?)?"
_LABEL = re.compile(rf"^((?:{_SECTION_WORDS})\s*\d*){_REPEAT_TAIL}\s*:\s*(.*)$", re.I)
_ANY_LABEL = re.compile(rf"^([^\W\d_][\w'-]*(?:\s+[^\W\d_][\w'-]*){{0,2}}(?:\s+\d+)?){_REPEAT_TAIL}\s*:\s*(.*)$")
_KEY = re.compile(rf"^key\s*:?\s*({ROOT}m?)(?=$|[\s,;()])", re.I)
# "Capo 2", "Capo: 3rd fret", "capo on the 5th": the number comes right after, or after two short words at most
_CAPO = re.compile(r"\bcapo\w*[\s:.]*(?:[^\W\d]{1,3}\s+){0,2}(\d{1,2})(?!\s*/)", re.I)
_TUNING = re.compile(r"^tuning\s*:?\s*(.+)$", re.I)
_DIRECTIVE = re.compile(r"^\{\s*([\w-]+)\s*(?::\s*(.*?))?\s*\}$")
_INLINE = re.compile(r"\[([^\]\s]{1,16})\]")
_START_OF = {"soc": "Chorus", "sov": "Verse", "sob": "Bridge"}


def _normalize(token: str) -> str:
    return token.replace("\u266f", "#").replace("\u266d", "b")


def is_chord(token: str) -> bool:
    token = _normalize(token)
    return bool(_CHORD.match(token)) and not re.match(r"^[A-H]\d{3,}", token)


def _is_tab(line: str) -> bool:
    return bool(re.match(r"^\s*[eEBGDAa]\|", line)) or "----" in line


def _without_loose_parens(t: str) -> str:
    """'( D5(9)/C' -> 'D5(9)/C': a parenthesis around a group of chords goes, the one inside a chord stays."""
    opened, closed = t.count("("), t.count(")")
    while opened > closed and t.startswith("("):
        t, opened = t[1:], opened - 1
    while closed > opened and t.endswith(")"):
        t, closed = t[:-1], closed - 1
    return t


def chord_line(line: str) -> list[str] | None:
    """The chords of a line made (almost) only of chords; None for lyrics, tablature, a label or an empty line.

    Bar lines, beat slashes and dots are not counted; "%" repeats the chord before it; "N.C." counts as a chord
    but is not returned (the aligner has no silence to place)."""
    if _is_tab(line):
        return None
    tokens = [_without_loose_parens(t) for t in _REPEAT_IN_LINE.sub(" ", line).replace("|", " ").split()]
    tokens = [t for t in tokens if t]
    if not tokens or (tokens[0].endswith(":") and not is_chord(tokens[0][:-1])):
        return None  # "Tuning: E A D G B E" is a label and its value, not chords
    chords: list[str] = []
    counted = others = 0
    for t in tokens:
        if t == "%":
            if chords:
                chords.append(chords[-1])
                counted += 1
            continue
        if _BEAT_MARK.match(t):
            continue
        counted += 1
        if _NO_CHORD.match(t):
            continue
        if is_chord(t):
            chords.append(_normalize(t))
        else:
            others += 1
    return chords if chords and (counted - others) / counted >= 0.75 else None


def _repeats(line: str) -> int:
    m = _REPEAT_AT_END.search(line)
    return min(8, int(m.group(1) or m.group(2))) if m else 1


class Slot(NamedTuple):
    """One chord of the chart as played: the chord as written, its section, and the chart line it was written on
    (1-based; None for a chart built in code without lines)."""

    chord: str
    section: str
    line: int | None


@dataclass
class Section:
    name: str
    chords: list[str] = field(default_factory=list)
    lines: list[int] = field(default_factory=list)  # the chart line of each chord (1-based)
    repeat: int = 1  # "Chorus (2x):" plays the whole section twice

    def add(self, chords: list[str], line: int, times: int = 1) -> None:
        self.chords += chords * times
        self.lines += [line] * (len(chords) * times)


@dataclass
class Chart:
    """A chart as read: `key`, `capo` and `tuning` as the text states them (None when it does not), its sections in
    order, and `notes`: the labelled lines it read as information rather than chords ("Tuning: ...", "Tempo: 90")."""

    key: str | None = None
    capo: int | None = None
    sections: list[Section] = field(default_factory=list)
    tuning: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def sequence(self) -> list[Slot]:
        """Every chord as played, with its section and line: [Slot('E', 'Intro', 2), Slot('B', 'Intro', 2), ...]."""
        return [
            Slot(c, s.name, ln)
            for s in self.sections
            for c, ln in zip(s.chords, s.lines if len(s.lines) == len(s.chords) else [None] * len(s.chords), strict=True)
        ]

    def transposed(self, semitones: int) -> Chart:
        return Chart(
            self.key and transpose(self.key, semitones),
            self.capo,
            [Section(s.name, [transpose(c, semitones) for c in s.chords], list(s.lines)) for s in self.sections],
            self.tuning,
            list(self.notes),
        )

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "capo": self.capo,
            "tuning": self.tuning,
            "sections": [{"name": s.name, "chords": s.chords, "lines": s.lines} for s in self.sections],
            "notes": self.notes,
        }


def read_chart(text: str) -> Chart:
    lines = re.sub(r"[\u200b-\u200d\ufeff]", "", str(text or "").replace("\r", "")).split("\n")
    chart = Chart()
    sections: list[tuple[Section, str]] = []  # with how it closes: "bracket", "label", "chordpro" or "" (unnamed)
    current: tuple[Section, str] | None = None
    unnamed = 0
    in_tab = False

    def tab_ahead(i: int) -> bool:
        nxt = [ln for ln in lines[i + 1 :] if ln.strip()][:2]
        return bool(nxt) and (_is_tab(nxt[0]) or (len(nxt) > 1 and chord_line(nxt[0]) is not None and _is_tab(nxt[1])))

    def chords_ahead(i: int) -> bool:
        nxt = [ln for ln in lines[i + 1 :] if ln.strip()][:1]
        return bool(nxt) and (chord_line(nxt[0]) is not None or bool(_inline(nxt[0])))

    def open_section(name: str, kind: str, times: int = 1) -> tuple[Section, str]:
        name = name.strip()
        sec = Section(name[:1].upper() + name[1:], repeat=times)
        sections.append((sec, kind))
        return sec, kind

    for i, raw in enumerate(lines):
        n = i + 1
        line = raw.replace("\t", "    ")
        t = line.strip()
        # a blank line ends an unnamed block; a bracketed section runs to the next one; a labelled one ("Intro:")
        # ends at a blank line unless tablature follows, so a riff written as tab stays in it
        if not t:
            if current and current[0].chords and (not current[1] or (current[1] == "label" and not tab_ahead(i))):
                current = None
            continue
        if m := _DIRECTIVE.match(t):
            name, value = m.group(1).lower(), (m.group(2) or "").strip()
            if name in ("key", "k") and value:
                chart.key = chart.key or value
            elif name == "capo" and value.isdigit():
                chart.capo = int(value)
            elif name in ("start_of_tab", "sot"):
                in_tab = True
            elif name in ("end_of_tab", "eot"):
                in_tab = False
            elif name.startswith("start_of_") or name in _START_OF:
                current = open_section(value or _START_OF.get(name) or name.removeprefix("start_of_").replace("_", " "), "chordpro")
            elif name.startswith("end_of_") or name in ("eoc", "eov", "eob"):
                current = None
            elif name in ("comment", "c", "ci") and re.fullmatch(rf"(?:{_SECTION_WORDS})\s*\d*", value, re.I):
                current = open_section(value, "chordpro")
            continue
        if in_tab:
            continue
        if chart.key is None and (m := _KEY.match(t)):
            chart.key = _normalize(m.group(1))
            continue
        if m := _TUNING.match(t):
            chart.tuning = m.group(1).strip()
            continue
        if (m := _CAPO.search(t)) and chord_line(t) is None and not _inline(t):
            chart.capo = int(m.group(1))
            continue
        inline = _inline(t)
        m = _BRACKET.match(t)
        if m and not is_chord(m.group(1)):
            name, rest = m.group(1), m.group(2) or ""
            times = _repeats(name)
            current = open_section(_REPEAT_AT_END.sub("", name) or name, "bracket", times)
            chords = chord_line(rest) if rest else None
            if chords:
                current[0].add(chords, n, _repeats(rest))
            continue
        m = _LABEL.match(t) or (_ANY_LABEL.match(t) if not inline else None)
        if m:
            rest = m.group(4) or ""
            chords = chord_line(rest) if rest else None
            # a label in another language is a section when chords follow it, on its line or the next one; a
            # label with one chord ("Key" in another language) or a tuning (six bare notes) is information
            tuning_like = bool(chords) and len(chords) >= 6 and all(re.fullmatch(ROOT, c) for c in chords)
            if _LABEL.match(t) or (not rest and chords_ahead(i)) or (chords and len(chords) >= 2 and not tuning_like):
                current = open_section(m.group(1), "label", min(8, int(m.group(2) or m.group(3) or 1)))
                if chords:
                    current[0].add(chords, n, _repeats(rest))
                continue
            if chords or re.search(r"\d", rest):
                chart.notes.append(t)
                continue
        chords = inline or chord_line(line)
        if not chords:
            continue
        if not current:
            unnamed += 1
            current = (Section(f"Part {unnamed}"), "")
            sections.append(current)
        current[0].add(chords, n, 1 if inline else _repeats(t))

    alive = [s for s, _ in sections if s.chords]
    for s in alive:
        if s.repeat > 1:
            s.chords, s.lines = s.chords * s.repeat, s.lines * s.repeat
    # a name that comes back gets the next free number, so the aligner knows it is another block
    used: set[str] = set()
    for s in alive:
        name, k = s.name, 1
        while name in used:
            k += 1
            name = f"{s.name} {k}"
        s.name = name
        used.add(name)
    chart.sections = alive
    return chart


def _inline(line: str) -> list[str]:
    """ChordPro's chords inline in the lyrics: '[G]Hello [D/F#]world' -> ['G', 'D/F#']."""
    found = _INLINE.findall(line)
    return [_normalize(c) for c in found if is_chord(c)] if found and all(is_chord(c) or _NO_CHORD.match(c) for c in found) else []
