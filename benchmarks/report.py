"""Print the tables of benchmarks/README.md from summaries benchmarks/guitarset.py wrote.

Usage: python benchmarks/report.py results/guitarset-test-0.1.0.json [another.json ...]
With several summaries of the same split, each ai-playalong row is repeated per summary, named by its version (by its
commit when it is not the first of that version, as the code between two releases is).

       python benchmarks/report.py --conditions clean.json noise.json ... [--conditions ...]
One line per summary of the doubts alone, to set the same split side by side in several conditions and versions.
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


def _version(summaries: list[dict], k: int) -> str:
    state = summaries[k]["ai-playalong"]
    earlier = any(s["ai-playalong"]["version"] == state["version"] for s in summaries[:k])
    return f"at {state.get('commit', state['sources_sha256'])}" if earlier else str(state["version"])


def _f1(v: dict) -> float:
    r, p = v["recall"]["value"], (v["precision"] or {"value": 0.0})["value"]
    return 2 * r * p / (r + p) if r + p else 0.0


def conditions(summaries: list[dict]) -> str:
    """The doubts of each summary on one line: the wrong third, the relative, and the doubts on the right chart."""
    lines = [
        "| Condition | Version | wrong third: recall, precision, F1 | relative: recall, precision, F1 | false doubts per minute |",
        "|---|---|---|---|---|",
    ]
    seen: list[dict] = []
    for s in summaries:
        same = [x for x in seen if x.get("condition", "clean") == s.get("condition", "clean")]
        version = _version([*same, s], len(same))
        cells = []
        for kind in ("third", "relative"):
            v = s["results"][kind]["ai-playalong"]
            precision = "n/a" if v["precision"] is None else f"{v['precision']['value']:.3f}"
            cells.append(f"{v['recall']['value']:.3f}, {precision}, {_f1(v):.3f}")
        false = s["results"]["chart"]["ai-playalong"]["false_doubts"]["per_minute"]
        lines.append(f"| {s.get('condition', 'clean')} | {version} | {cells[0]} | {cells[1]} | {false:.2f} |")
        seen.append(s)
    return "\n".join(lines)


def _rows(summaries: list[dict], run: str) -> list[tuple[str, dict]]:
    ours = []
    for k, s in enumerate(summaries):
        name = NAMES["ai-playalong"] + (" " + _version(summaries, k) if len(summaries) > 1 else "")
        if "ai-playalong" in s["results"][run]:
            ours.append((name, s["results"][run]["ai-playalong"]))
    others = [
        (NAMES.get(system, system), v) for system, v in summaries[0]["results"][run].items() if system not in ("excerpts", "ai-playalong")
    ]
    return [*ours, *others]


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
    files = [f for f in sys.argv[1:] if f != "--conditions"]
    loaded = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    print(conditions(loaded) if "--conditions" in sys.argv[1:] else report(loaded))
