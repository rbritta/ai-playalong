"""Read a chord chart as plain text: the chords in the order they are played, by section.

It reads charts the way chord sites and songbooks write them: chord lines above the lyrics, sections in
brackets ("[Chorus]") or as a label ("Verse 2:", or any word and a colon above a chord line), "(2x)" or "x2"
at the end of a line or of a section's name, "Key: E", "Capo 2", bar lines and beat slashes ("| G / / / |"),
tablature, which is skipped, and ChordPro (chords inline in brackets, {start_of_chorus}, {key}, {capo}). It
needs no network and no model.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .chords import BASS, ROOT, spell, transpose, uses_flats

_CHORD = re.compile(rf"^{ROOT}(?:m(?!a)|maj|min|dim|aug|sus|add|M|\u00ba|\u00b0|\u00f8|\u0394|\+|-|\d|\(|\)|b|#|/(?:{BASS})?)*$")
_NO_CHORD = re.compile(r"^n\.?c\.?$", re.I)
# a minor chord written in lower case ("am", "f#m7"), read only beside at least two chords written properly
_LOWER_MINOR = re.compile(r"^([a-g])([#b]?m7?)$")
_BEAT_MARK = re.compile(r"^[/.%:|\-]+$")
# repeat bars: |: G D :| plays twice, :|x3 or :| (3x) three times
_REPEAT_BARS = re.compile(r"^\s*\|{1,2}:(.*):\|{1,2}\s*(?:x\s*(\d+)|\(?\s*(\d+)\s*x\s*\)?)?\s*$", re.I)
_REPEAT_IN_LINE = re.compile(r"\(\s*\d+\s*x\s*\)|\(\s*x\s*\d+\s*\)|\b\d+\s*x\b|\bx\s*\d+\b", re.I)
_REPEAT_AT_END = re.compile(r"\(?\s*(?:(\d+)\s*x|x\s*(\d+))\s*\)?\s*$", re.I)
# section names in English; a label in another language is a section when a chord line follows it
_SECTION_WORDS = (
    "intro|introduction|verse|pre-?chorus|chorus|refrain|bridge|solo|instrumental|interlude|riff|hook|break|outro|ending|coda|tag|part"
)
_BRACKET = re.compile(r"^\[([^\]]{1,40})\]\s*(.*)$")
_REPEAT_TAIL = r"(?:\s*\(?\s*(?:(\d+)\s*x|x\s*(\d+))\s*\)?)?"
_LABEL = re.compile(rf"^((?:{_SECTION_WORDS})\s*\d*){_REPEAT_TAIL}\s*:\s*(.*)$", re.I)
# a label in another language starts with a capital ("Estribillo:", "Strophe 2:"), so a lyric ("and she said:") is not one
_ANY_LABEL = re.compile(rf"^([^\W\d_a-z][\w'-]*(?:\s+[^\W\d_][\w'-]*){{0,2}}(?:\s+\d+)?){_REPEAT_TAIL}\s*:\s*(.*)$")
_KEY = re.compile(rf"^key\s*:?\s*({ROOT}m?)(?=$|[\s,;()])", re.I)
# "Capo 2", "Capo: 3rd fret", "capo on the 5th": the number comes right after, or after two short words at most
_CAPO = re.compile(r"\bcapo\b[\s:.]*(?:[^\W\d]{1,3}\s+){0,2}(\d{1,2})(?![\d/]|\s*/)", re.I)
# "Tuning: E A D G B E", "Tuning Eb Ab Db Gb Bb Eb", "Tuning: half step down": a colon, or notes or a tuning word after
# it, so a lyric that starts with the word is not taken for one
_TUNING = re.compile(
    r"^tuning\s*(?::\s*|\s+(?=(?:[A-Ga-g][#b]?\s+){3,}[A-Ga-g][#b]?\s*(?:[,;]|$)|standard|drop\b|open\b|half\b|whole\b|down\b))"
    r"(.+?)\s*(?:[,;]\s*(?=capo\b)|$)",
    re.I,
)
# a remark in parentheses among the chords ("(palm mute)", "(let ring)"); "(9)", "(2x)" or "(add9)" have a digit
_REMARK = re.compile(r"\((?![^)]*\d)[^)]*[^\W\d_]{3,}[^)]*\)")
_DIRECTIVE = re.compile(r"^\{\s*([\w-]+)\s*(?::\s*(.*?))?\s*\}$")
_INLINE = re.compile(r"\[([^\]\s]{1,16})\]")
_START_OF = {"soc": "Chorus", "sov": "Verse", "sob": "Bridge"}


def _normalize(token: str) -> str:
    return token.replace("\u266f", "#").replace("\u266d", "b")


def is_chord(token: str) -> bool:
    token = _normalize(token)
    return bool(_CHORD.match(token)) and not re.match(r"^[A-H]\d{3,}", token)


def _is_tab(line: str) -> bool:
    # a string name and a bar (e|--0--), or a run of dashes with fret numbers in it; dashes alone hold a chord
    return bool(re.match(r"^\s*[eEBGDAa]\|[-\d|hpbx/\\~]", line)) or bool(re.search(r"-{2,}\d+-|\d-{3,}", line))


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
    if m := _REPEAT_BARS.match(line):
        inner = chord_line(m.group(1))
        return inner * min(8, int(m.group(2) or m.group(3) or 2)) if inner else None
    tokens = [_without_loose_parens(t) for t in _REPEAT_IN_LINE.sub(" ", _REMARK.sub(" ", line)).replace("|", " ").split()]
    tokens = [t for t in tokens if t]
    if not tokens or (tokens[0].endswith(":") and not is_chord(tokens[0][:-1])):
        return None  # "Tuning: E A D G B E" is a label and its value, not chords
    if sum(is_chord(t) for t in tokens) < 2:
        tokens = [t if not _LOWER_MINOR.match(t) else "\0" for t in tokens]  # "em" and "am" are words, too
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
        elif m := _LOWER_MINOR.match(t):
            chords.append(m.group(1).upper() + m.group(2))
        else:
            others += 1
    return chords if chords and (counted - others) / counted >= 0.75 else None


def _repeats(line: str) -> int:
    if _REPEAT_BARS.match(line):
        return 1  # chord_line already wrote the repeat out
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
    """A section as played: its chords in order, repeats written out, and the chart line of each (1-based)."""

    name: str
    chords: list[str] = field(default_factory=list)
    lines: list[int] = field(default_factory=list)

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
        """The chart moved by semitones, spelled with flats or sharps as its new key is written (sharps without a key)."""
        key = transpose(self.key, semitones) if self.key else None
        flats = uses_flats(key)

        def move(name: str) -> str:
            return spell(transpose(name, semitones), flats) if semitones else name

        return Chart(
            key and spell(key, flats),
            self.capo,
            [Section(s.name, [move(c) for c in s.chords], list(s.lines)) for s in self.sections],
            self.tuning,
            list(self.notes),
        )

    def to_dict(self) -> dict[str, Any]:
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
    plays: dict[int, int] = {}  # times a section is played, by id: "Chorus (2x):" plays the whole section twice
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
        sec = Section(name[:1].upper() + name[1:])
        plays[id(sec)] = times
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
            elif name in ("comment", "c", "ci") and (
                re.fullmatch(rf"(?:{_SECTION_WORDS})\s*\d*", value, re.I)
                # a section name in another language: a short capitalized label right above chords
                or (re.fullmatch(r"[^\W\d_a-z][\w'-]*(?:\s+[\w'-]+){0,2}", value) and chords_ahead(i))
            ):
                current = open_section(value, "chordpro")
            continue
        if in_tab:
            continue
        capo = _CAPO.search(t)
        # the capo can share a line with the key or the tuning ("Key: G  Capo: 2"); a number above 12 is not a capo
        if capo and int(capo.group(1)) <= 12 and chord_line(t) is None and not _inline(t):
            chart.capo = int(capo.group(1))
            if not (_KEY.match(t) or _TUNING.match(t)):
                continue
        if chart.key is None and (m := _KEY.match(t)):
            chart.key = _normalize(m.group(1))
            continue
        if m := _TUNING.match(t):
            chart.tuning = m.group(1).strip()
            continue
        inline = _inline(t)
        m = _BRACKET.match(t)
        if m and not is_chord(m.group(1)):
            name, rest = m.group(1), m.group(2) or ""
            # "[Chorus (2x)]" or "[Chorus] x2": the repeat may be inside the brackets or right after them
            after = _REPEAT_AT_END.fullmatch(rest.strip()) if rest.strip() else None
            times = _repeats(name) if not after else min(8, int(after.group(1) or after.group(2)))
            rest = "" if after else rest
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
            tuning_like = chords is not None and len(chords) >= 6 and all(re.fullmatch(ROOT, c) for c in chords)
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
        times = plays.get(id(s), 1)
        s.chords, s.lines = s.chords * times, s.lines * times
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


_STANDARD = (4, 9, 2, 7, 11, 4)  # E A D G B E, low to high
_TUNING_WORDS = [  # the first that matches wins
    (r"\b(?:half|1/2)[\s-]*(?:a\s+)?step\s+up", 1),
    (r"\b(?:half|1/2)[\s-]*(?:a\s+)?step\s+down|\b(?:e\s?b|d#)\s+(?:standard|tuning)", -1),
    (r"\b(?:whole|full|1)[\s-]*(?:a\s+)?step\s+down|\bd\s+(?:standard|tuning)\b", -2),
    (r"\bdrop\s+(?:c#|db)(?![\w#])", -1),
    (r"\bdrop\s+c(?![\w#])", -2),
    (r"\bdrop\s+d(?![\w#])", 0),
    (r"\bstandard\b", 0),
]


def tuning_offset(tuning: str | None) -> int | None:
    """Semitones a chart's tuning moves what its shapes sound: -1 for a half step down ("Eb Ab Db Gb Bb Eb", "half step
    down", "Eb standard"), 0 for standard and for drop D (only the low string moves), None when it cannot tell (an
    open tuning changes the shapes themselves)."""
    from .chords import PITCH

    text = (tuning or "").strip()
    if not text:
        return None
    notes = re.findall(r"(?<![\w#])([A-Ga-g][#b]?)(?![\w#])", text)
    if len(notes) == 6:
        names = [n[:1].upper() + n[1:] for n in notes]
        pitches = [PITCH[n] for n in names if n in PITCH]
        if len(pitches) == 6:
            moves = {(p - q) % 12 for p, q in zip(pitches, _STANDARD, strict=True)}
            moves_upper = {(p - q) % 12 for p, q in zip(pitches[1:], _STANDARD[1:], strict=True)}
            # every string moved alike, or all but the low one (a drop tuning)
            for found in (moves, moves_upper):
                if len(found) == 1:
                    k = found.pop()
                    return k - 12 if k > 6 else k
            return None
    for pattern, k in _TUNING_WORDS:
        if re.search(pattern, text, re.I):
            return k
    return None


def decode_chart(data: bytes) -> str:
    """A chart file's text: UTF-8 or UTF-16 (with a BOM), else UTF-8, else Windows-1252, which most other charts are.
    Raises ValueError for a file that is not text (an audio file passed as the chart)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    sample = text[:4096]
    if "\x00" in sample or sum(ch < " " and ch not in "\t\r\n\f" for ch in sample) > len(sample) // 50:
        raise ValueError("the chart is not a text file")
    return text


def read_chart_file(path: str | os.PathLike[str]) -> Chart:
    """read_chart on a file, decoded as decode_chart decodes it."""
    return read_chart(decode_chart(Path(path).read_bytes()))


def _inline(line: str) -> list[str]:
    """ChordPro's chords inline in the lyrics: '[G]Hello [D/F#]world' -> ['G', 'D/F#']."""
    found = _INLINE.findall(line)
    return [_normalize(c) for c in found if is_chord(c)] if found and all(is_chord(c) or _NO_CHORD.match(c) for c in found) else []
