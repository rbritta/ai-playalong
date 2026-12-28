"""ai-playalong: separate, chart, align, demo.

Exit codes: 0 done, 1 a chart with no chords (`chart`), 2 an error (a message on stderr; AI_PLAYALONG_DEBUG=1
shows the traceback).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TextIO

from . import __version__
from .result import AlignResult


def _clock(s: float) -> str:
    tenths = int(round(s * 10))
    return f"{tenths // 600}:{(tenths % 600) / 10:04.1f}"


def _quoted(path: str) -> str:
    return f'"{path}"' if any(c in path for c in " &()'") else path


def _read_text(name: str) -> str:
    """A chart file, or stdin for '-', decoded as the library decodes chart files."""
    from .chart import decode_chart

    return decode_chart(sys.stdin.buffer.read() if name == "-" else Path(name).read_bytes())


def _print_alignment(r: AlignResult, out: TextIO | None = None) -> None:
    out = out or sys.stdout
    key = r["key"]
    n = r["shift"]
    shift = f", chart moved {n:+d} semitone{'s' if abs(n) != 1 else ''}" if r["with_chart"] and n else ""
    ambiguous = " or its relative" if key["ambiguous"] and key["name"] else ""
    print(f"key {key['name'] or '?'}{ambiguous}, {r['bpm']} BPM, tuning {r['tuning_cents']:+d} cents{shift}", file=out)
    width = max([len(g["chord"]) for g in r["chords"]] + [3])
    sections = max([len(g["section"] or "") for g in r["chords"]] + [0])
    doubtful = {d["index"] for s in r["doubts"] for d in s["items"]}
    for i, g in enumerate(r["chords"]):
        line = f"{_clock(g['start']):>7} {_clock(g['end']):>7}  "
        if g["chord"] == "N":
            print(line + "-", file=out)
            continue
        line += f"{g['chord']:<{width}}"
        if sections:
            line += f"  {g['section'] or '':<{sections}}"
        if g["chart_chord"] and r["shift"]:
            line += f"  {g['chart_chord'] + ' shape':<{width + 6}}"
        print((line + ("  ?" if i in doubtful else "")).rstrip(), file=out)
    n = sum(len(s["items"]) for s in r["doubts"])
    if n:
        print(f"\n{n} {'doubt' if n == 1 else 'doubts'} to settle by ear:", file=out)
        for s in r["doubts"]:
            for d in s["items"]:
                print(f"{_clock(d['start']):>7} {_clock(d['end']):>7}  {d['reason']}", file=out)
    for a in r["advice"]:
        print(f"\nnote: {a}", file=out)


def main(argv: list[str] | None = None) -> int:
    # chord names carry symbols (the degree sign, the triangle) that a Windows console code page cannot print
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        prog="ai-playalong", description="Separate a song, put its chart's chords on the timeline, flag the doubts."
    )
    ap.add_argument("--version", action="version", version=f"ai-playalong {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("separate", help="split a song into stems with Demucs (needs ai-playalong[separate] and ffmpeg)")
    a.add_argument("audio")
    a.add_argument("out_dir")
    a.add_argument("--wav", action="store_true", help="write WAV instead of MP3")
    a.add_argument("--timeout", type=float, help="give up after this many seconds")

    c = sub.add_parser("chart", help="read a chord chart (a text file, or - for stdin) and print what was understood")
    c.add_argument("file")
    c.add_argument("--json", action="store_true")

    b = sub.add_parser("align", help="put a chart's chords on the song's timeline")
    b.add_argument("source", help="a folder of stems (guitar required) or one audio file")
    b.add_argument("--chart", help="the chart as a text file, or - for stdin; without it the chords are detected from the audio")
    b.add_argument("--capo", type=int, help="the capo the chart's shapes assume (default: the chart's own Capo line)")
    b.add_argument("--transpose", type=int, default=0, help="semitones added to the capo, e.g. -1 for a guitar tuned a half step down")
    b.add_argument("--json", action="store_true")

    d = sub.add_parser("demo", help="write a synthesized song (stems, mix, chart) to try align on")
    d.add_argument("folder")

    o = ap.parse_args(argv)
    try:
        if o.cmd == "separate":
            from .separation import separate

            stems = separate(o.audio, o.out_dir, mp3=not o.wav, timeout=o.timeout, progress=sys.stderr.isatty())
            for name, stem in stems.items():
                print(f"{name:<7} {stem['db']:>6.1f} dB  {stem['path']}")
            return 0
        if o.cmd == "chart":
            from .chart import read_chart

            chart = read_chart(_read_text(o.file))
            if o.json:
                print(json.dumps(chart.to_dict(), ensure_ascii=False, indent=2))
            else:
                tuning = f", tuning {chart.tuning}" if chart.tuning else ""
                print(f"key {chart.key or '?'}, capo {chart.capo if chart.capo is not None else '-'}{tuning}")
                for s in chart.sections:
                    print(f"{s.name}: {' '.join(s.chords)}")
                for note in chart.notes:
                    print(f"(not read as chords: {note})")
            if not chart.sections:
                print("ai-playalong: no chord lines found in the chart", file=sys.stderr)
                return 1
            return 0
        if o.cmd == "align":
            from .aligner import align

            if o.chart == "":
                raise ValueError("--chart needs a file name (or - for stdin)")
            if o.chart is None and (o.capo is not None or o.transpose):
                raise ValueError("--capo and --transpose move a chart's chords: they need --chart")
            text = _read_text(o.chart) if o.chart else None
            r = align(o.source, text, capo=o.capo, transpose_by=o.transpose)
            if o.json:
                print(json.dumps(r, ensure_ascii=False, allow_nan=False))
            else:
                _print_alignment(r)
            return 0
        from .synth import write_demo

        folder = Path(o.folder)
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ValueError(f"{folder} is not empty: the demo writes stems, song.wav and chart.txt, so give it a new folder")
        w = write_demo(folder)
        print(f"wrote {w['stems']}, {w['song']} and {w['chart']}")
        print(f"next: ai-playalong align {_quoted(w['stems'])} --chart {_quoted(w['chart'])}")
        return 0
    except KeyboardInterrupt:
        print("ai-playalong: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - a command line tool answers with a message, not a traceback
        if os.environ.get("AI_PLAYALONG_DEBUG", "").lower() in ("1", "true", "yes"):
            raise
        detail = str(e) or type(e).__name__
        known = isinstance(e, (OSError, ValueError, RuntimeError))
        print(f"ai-playalong: {detail}" if known else f"ai-playalong: {type(e).__name__}: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
