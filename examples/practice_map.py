"""A practice map for a play-along player: the chords on the timeline, where each one is on the chart, and the
doubts to settle by ear, as one JSON file a web or mobile player can load.

    ai-playalong demo demo
    python examples/practice_map.py demo/stems demo/chart.txt map.json

Pass a song file instead of a folder of stems to skip separation; with the `separate` extra installed, pass
--separate to split the song first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_playalong import align


def practice_map(source: str, chart_file: str, capo: int | None = None, transpose_by: int = 0) -> dict:
    r = align(source, Path(chart_file), capo=capo, transpose_by=transpose_by)
    return {
        "key": r["key"]["name"],
        "bpm": r["bpm"],
        "capo": r["capo"],
        "tuning": r["tuning_offset"],
        # what the player scrolls: the shape to play (as written on the chart) and what it sounds like
        "chords": [
            {
                "at": g["start"],
                "until": g["end"],
                "play": g["chart_chord"],
                "sounds": g["chord"],
                "section": g["section"],
                "chart_line": g["line"],
            }
            for g in r["chords"]
            if g["chord"] != "N"
        ],
        # what to listen to before trusting the map
        "check": [{"at": d["start"], "until": d["end"], "why": d["reason"]} for s in r["doubts"] for d in s["items"]],
        "notes": r["advice"],
        # the beats, for a click track or for scrolling in time
        "beats": r["beats"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a folder of stems or a song file")
    ap.add_argument("chart")
    ap.add_argument("out")
    ap.add_argument("--capo", type=int, help="the fret of the capo, when the chart does not say it")
    ap.add_argument("--transpose", type=int, default=0, help="semitones the song is moved from the chart")
    ap.add_argument("--separate", action="store_true", help="split the song into stems first (needs the separate extra)")
    o = ap.parse_args()
    source = o.source
    if o.separate:
        from ai_playalong import separate

        stems = Path(o.out).with_suffix("") / "stems"
        separate(o.source, stems)
        source = str(stems)
    m = practice_map(source, o.chart, o.capo, o.transpose)
    Path(o.out).write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"{len(m['chords'])} chords, {len(m['check'])} to check, written to {o.out}")


if __name__ == "__main__":
    main()
