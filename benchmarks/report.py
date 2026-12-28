"""Print the tables of benchmarks/README.md from summaries benchmarks/guitarset.py wrote.

Usage: python benchmarks/report.py results/guitarset-test-0.1.0.json [another.json ...]
With several summaries of the same split, each ai-playalong row is repeated per summary, named by its version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NAMES = {
    "ai-playalong": "ai-playalong",
    "dtw": "plain DTW",
    "madmom_cnn": "madmom, CNN + CRF",
    "madmom_deep_chroma": "madmom, deep chroma + CRF",
    "dtw+madmom": "madmom against the DTW-aligned chart",
}


def _ratio(x: dict | None) -> str:
    return "n/a" if x is None else f"{x['value']:.3f} ({x['low']:.3f} to {x['high']:.3f})"


def _rows(summaries: list[dict], run: str) -> list[tuple[str, dict]]:
    out = []
    for k, s in enumerate(summaries):
        for system, numbers in s["results"][run].items():
            if system == "excerpts" or (k and system != "ai-playalong"):
                continue
            name = NAMES.get(system, system)
            if system == "ai-playalong" and len(summaries) > 1:
                name += f" {s['ai-playalong']['version']}"
            out.append((name, numbers))
    return out


def report(summaries: list[dict]) -> str:
    first = summaries[0]
    lines = [
        f"Split `{first['split']}`: players {', '.join(first['players'])}, {first['excerpts']} excerpts, {first['minutes']} minutes.",
        "",
    ]
    titles = {
        "detect": "No chart: the chords detected",
        "chart": "The lead sheet as the chart, every chord written",
        "once": "The lead sheet written once where the excerpt plays its phrase twice",
    }
    for run, title in titles.items():
        rows = [(n, v) for n, v in _rows(summaries, run) if "majmin" in v]
        if not rows:
            continue
        doubts = any("false_doubts" in v for _, v in rows)
        lines += [f"**{title}** ({first['results'][run]['excerpts']} excerpts)", ""]
        lines += ["| | majmin | root | chord change, median | within 100 ms |" + (" false doubts per minute |" if doubts else "")]
        lines += ["|---|---|---|---|---|" + ("---|" if doubts else "")]
        for name, v in rows:
            row = (
                f"| {name} | {_ratio(v['majmin'])} | {_ratio(v['root'])} | {v['edge_ms']['median']} ms | {v['edge_ms']['within_100']:.0%} |"
            )
            if doubts:
                row += f" {v['false_doubts']['per_minute']:.2f} |" if "false_doubts" in v else " |"
            lines.append(row)
        lines.append("")
    kinds = {"third": "One chord with the wrong third (major for minor)", "relative": "One chord swapped for its relative"}
    for kind, title in kinds.items():
        rows = _rows(summaries, kind)
        if not rows:
            continue
        lines += [f"**{title}** ({rows[0][1]['wrong_chords']} charts, each with one chord wrong)", ""]
        lines += ["| | recall | recall, right chord named | precision | doubts |", "|---|---|---|---|---|"]
        for name, v in rows:
            lines.append(f"| {name} | {_ratio(v['recall'])} | {_ratio(v['recall_named'])} | {_ratio(v['precision'])} | {v['doubts']} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(report([json.loads(Path(f).read_text(encoding="utf-8")) for f in sys.argv[1:]]))
