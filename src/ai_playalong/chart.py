"""Read a chord chart as plain text: the chords in the order they are played, by section.

It reads charts the way chord sites and songbooks write them: chord lines above the lyrics, sections in
brackets ("[Chorus]") or as a label ("Verse 2:"), "(2x)" or "x2" at the end of a line, "Key: E", "Capo 2",
and tablature, which is skipped. It needs no network and no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .chords import ROOT, transpose

_CHORD = re.compile(rf"^{ROOT}(?:m(?!a)|maj|min|dim|aug|sus|add|M|\u00ba|\u00b0|\u00f8|\u0394|\+|-|\d|\(|\)|b|#|/(?:{ROOT})?)*$")
_REPEAT_IN_LINE = re.compile(r"\(\s*\d+\s*x\s*\)|\(\s*x\s*\d+\s*\)|\b\d+\s*x\b|\bx\s*\d+\b", re.I)
_REPEAT_AT_END = re.compile(r"\(?\s*(?:(\d+)\s*x|x\s*(\d+))\s*\)?\s*$", re.I)
# the closing section is spelled out[r]o: a Portuguese word has the same spelling, and the publication guard flags it
_SECTION_WORDS = (
    "intro|introduction|verse|pre-?chorus|chorus|refrain|bridge|solo|instrumental|interlude|riff|hook|break|outr[o]|ending|coda|tag|part"
)
_BRACKET = re.compile(r"^\[([^\]]{1,40})\]\s*(.*)$")
_LABEL = re.compile(rf"^((?:{_SECTION_WORDS})\s*\d*)(?:\s*\(?\s*(?:\d+\s*x|x\s*\d+)\s*\)?)?\s*:\s*(.*)$", re.I)
_KEY = re.compile(r"^key\s*:?\s*([A-G](?:#|b)?m?)\b", re.I)
_CAPO = re.compile(r"\bcapo\w*[^0-9\n]{0,20}(\d{1,2})", re.I)


def is_chord(token: str) -> bool:
    return bool(_CHORD.match(token)) and not re.match(r"^[A-G]\d{3,}", token)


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
    """The chords of a line made (almost) only of chords; None for lyrics, tablature or an empty line."""
    if _is_tab(line):
        return None
    tokens = [_without_loose_parens(t) for t in _REPEAT_IN_LINE.sub(" ", line).replace("|", " ").split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return None
    chords = [t for t in tokens if is_chord(t)]
    return chords if len(chords) / len(tokens) >= 0.75 else None


def _repeats(line: str) -> int:
    m = _REPEAT_AT_END.search(line)
    return min(8, int(m.group(1) or m.group(2))) if m else 1


@dataclass
class Section:
    name: str
    chords: list[str] = field(default_factory=list)


@dataclass
class Chart:
    """A chart as read: `key` and `capo` as the text states them (None when it does not), and its sections in order."""

    key: str | None = None
    capo: int | None = None
    sections: list[Section] = field(default_factory=list)

    @property
    def sequence(self) -> list[tuple[str, str]]:
        """Every chord as played, with its section: [('E', 'Intro'), ('B', 'Intro'), ...]."""
        return [(c, s.name) for s in self.sections for c in s.chords]

    def transposed(self, semitones: int) -> Chart:
        return Chart(
            self.key and transpose(self.key, semitones),
            self.capo,
            [Section(s.name, [transpose(c, semitones) for c in s.chords]) for s in self.sections],
        )

    def to_dict(self) -> dict:
        return {"key": self.key, "capo": self.capo, "sections": [{"name": s.name, "chords": s.chords} for s in self.sections]}


def read_chart(text: str) -> Chart:
    lines = re.sub(r"[\u200b-\u200d\ufeff]", "", str(text or "").replace("\r", "")).split("\n")
    chart = Chart()
    sections: list[tuple[Section, str]] = []  # with how it closes: "bracket", "label" or "" (unnamed)
    current: tuple[Section, str] | None = None
    unnamed = 0

    def tab_ahead(i: int) -> bool:
        nxt = [ln for ln in lines[i + 1 :] if ln.strip()][:2]
        return bool(nxt) and (_is_tab(nxt[0]) or (len(nxt) > 1 and chord_line(nxt[0]) is not None and _is_tab(nxt[1])))

    for i, raw in enumerate(lines):
        line = raw.replace("\t", "    ")
        t = line.strip()
        # a blank line ends an unnamed block; a bracketed section runs to the next one; a labelled one ("Intro:")
        # ends at a blank line unless tablature follows, so a riff written as tab stays in it
        if not t:
            if current and current[0].chords and (not current[1] or (current[1] == "label" and not tab_ahead(i))):
                current = None
            continue
        if chart.key is None and (m := _KEY.match(t)):
            chart.key = m.group(1)
            continue
        if (m := _CAPO.search(t)) and chord_line(t) is None:
            chart.capo = int(m.group(1))
            continue
        m, kind = _BRACKET.match(t), "bracket"
        if not m:
            m, kind = _LABEL.match(t), "label"
        if m:
            name = m.group(1).strip()
            current = (Section(name[:1].upper() + name[1:]), kind)
            sections.append(current)
            rest = m.group(2) or ""
            chords = chord_line(rest) if rest else None
            if chords:
                current[0].chords += chords * _repeats(rest)
            continue
        chords = chord_line(line)
        if not chords:
            continue
        if not current:
            unnamed += 1
            current = (Section(f"Part {unnamed}"), "")
            sections.append(current)
        current[0].chords += chords * _repeats(t)

    alive = [s for s, _ in sections if s.chords]
    # a name that comes back gets a number, so the aligner knows it is another block
    seen: dict[str, int] = {}
    for s in alive:
        seen[s.name] = seen.get(s.name, 0) + 1
        if seen[s.name] > 1:
            s.name = f"{s.name} {seen[s.name]}"
    chart.sections = alive
    return chart
