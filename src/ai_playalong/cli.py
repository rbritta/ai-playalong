"""ai-playalong: separate, chart, align, demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _clock(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


def _print_alignment(r: dict, out=None) -> None:
    out = out or sys.stdout
    key = r["key"]
    shift = f", chart moved {r['shift']:+d} semitones" if r["with_chart"] and r["shift"] else ""
    print(f"key {key['name']} (correlation {key['correlation']}), {r['bpm']} BPM, tuning {r['tuning_cents']:+d} cents{shift}", file=out)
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
        if g["chart_chord"] and g["chart_chord"] != g["chord"]:
            line += f"  {g['chart_chord'] + ' shape':<{width + 6}}"
        print((line + ("  ?" if i in doubtful else "")).rstrip(), file=out)
    n = sum(len(s["items"]) for s in r["doubts"])
    if n:
        print(f"\n{n} {'doubt' if n == 1 else 'doubts'} to settle by ear:", file=out)
        for s in r["doubts"]:
            for d in s["items"]:
                print(f"{_clock(d['start']):>7} {_clock(d['end']):>7}  {d['reason']}", file=out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ai-playalong", description="Separate a song, put its chart's chords on the timeline, flag the doubts."
    )
    ap.add_argument("--version", action="version", version=f"ai-playalong {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("separate", help="split a song into stems with Demucs (needs ai-playalong[separate])")
    a.add_argument("audio")
    a.add_argument("out_dir")
    a.add_argument("--wav", action="store_true", help="write WAV instead of MP3")

    c = sub.add_parser("chart", help="read a chord chart (a text file, or - for stdin) and print what was understood")
    c.add_argument("file")
    c.add_argument("--json", action="store_true")

    b = sub.add_parser("align", help="put a chart's chords on the song's timeline")
    b.add_argument("source", help="a folder of stems (guitar required) or one audio file")
    b.add_argument("--chart", help="the chart as a text file; without it the chords are detected from the audio")
    b.add_argument("--capo", type=int, help="the capo the chart's shapes assume (default: the chart's own Capo line)")
    b.add_argument("--transpose", type=int, default=0, help="semitones more, e.g. -1 for a guitar tuned a half step down")
    b.add_argument("--json", action="store_true")

    d = sub.add_parser("demo", help="write a synthesized song (stems, mix, chart) to try align on")
    d.add_argument("folder")

    o = ap.parse_args(argv)
    try:
        if o.cmd == "separate":
            from .separation import separate

            stems = separate(o.audio, o.out_dir, mp3=not o.wav)
            for name, s in stems.items():
                print(f"{name:<7} {s['db']:>6.1f} dB  {s['path']}")
            return 0
        if o.cmd == "chart":
            from .chart import read_chart

            text = sys.stdin.read() if o.file == "-" else Path(o.file).read_text(encoding="utf-8")
            chart = read_chart(text)
            if o.json:
                print(json.dumps(chart.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(f"key {chart.key or '?'}, capo {chart.capo if chart.capo is not None else '-'}")
                for s in chart.sections:
                    print(f"{s.name}: {' '.join(s.chords)}")
            return 0 if chart.sections else 1
        if o.cmd == "align":
            from .aligner import align

            chart = Path(o.chart).read_text(encoding="utf-8") if o.chart else None
            r = align(o.source, chart, capo=o.capo, transpose_by=o.transpose)
            if o.json:
                print(json.dumps(r, ensure_ascii=False))
            else:
                _print_alignment(r)
            return 0
        from .synth import write_demo

        w = write_demo(o.folder)
        print(f"wrote {w['stems']}, {w['song']} and {w['chart']}")
        print(f"next: ai-playalong align {w['stems']} --chart {w['chart']}")
        return 0
    except (FileNotFoundError, RuntimeError) as e:
        print(f"ai-playalong: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
