"""Measure ai-playalong on GuitarSet with mir_eval, beside two baselines.

GuitarSet (Xi, Bittner, Pauwels, Ye and Bello, ISMIR 2018; CC BY 4.0) has 180 comping excerpts: six players, each
playing 30 lead sheets (five styles, three progressions, two tempi) on an acoustic guitar. Each comes with the
lead sheet's chords on the timeline. The lead sheet is the chart here, and its timeline is the reference.

What is measured, per excerpt:

- `detect`: the chords `align` finds with no chart, against the reference (mir_eval's majmin and root), beside
  madmom's two chord recognisers when their output is in `--madmom`.
- `chart`: the lead sheet aligned by `align`, against the reference, beside plain DTW over the same chart; and the
  doubts it raises, which are all false, since the chart is right.
- `once`: the same with the chart written once where the excerpt plays its phrase twice, as charts are written.
- `third`, `relative`: the chart with one chord made wrong (major for minor, or the relative chord), once per chord
  of the chart; whether a doubt lands on it (recall) and how many doubts land elsewhere (precision), beside the
  disagreements between madmom and the DTW-aligned chart.

The players are split in two: 00, 01 and 02 are the calibration set, where weights and thresholds may be tuned;
03, 04 and 05 are the test set, which is only ever measured.

Usage: python benchmarks/guitarset.py --data path/to/guitarset --split test --out results.json
(see benchmarks/README.md for where the data comes from).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROTOCOL = 1
SPLITS = {"calibration": ("00", "01", "02"), "test": ("03", "04", "05")}
NO_CHORD = "N"
# a chart chord made wrong counts as found when doubts cover half a second of it (or half of it, if it is shorter),
# and a doubt counts as true when at least half of it lies on chords the chart has wrong
FOUND_SECONDS = 0.5
TRUE_SHARE = 0.5
BOOTSTRAP = 1000
ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DEGREES = ["1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7"]
# interval sets Harte's syntax has a shorthand for
SHORTHAND = {
    (0, 4, 7): "maj",
    (0, 3, 7): "min",
    (0, 4, 7, 10): "7",
    (0, 3, 7, 10): "min7",
    (0, 4, 7, 11): "maj7",
    (0, 3, 7, 11): "minmaj7",
    (0, 3, 6): "dim",
    (0, 3, 6, 10): "hdim7",
    (0, 4, 8): "aug",
    (0, 2, 7): "sus2",
    (0, 5, 7): "sus4",
    (0, 4, 7, 9): "maj6",
    (0, 3, 7, 9): "min6",
}
CHART_SUFFIX = {"maj": "", "min": "m", "7": "7", "min7": "m7", "maj7": "maj7", "hdim7": "m7b5", "dim": "dim"}


# ---------------------------------------------------------------------------------------------------------------
# chord names: Harte's syntax (the annotations, mir_eval) and chart names (ai-playalong)


def to_harte(name: str | None) -> str:
    """A chord name as ai-playalong writes it in Harte's syntax: 'F#m7/A' -> 'F#:min7/b3'; silence is 'N'."""
    from ai_playalong.chords import parse_chord

    c = parse_chord(name) if name and name != NO_CHORD else None
    if c is None:
        return NO_CHORD
    steps = tuple(sorted({(n - c.root) % 12 for n in c.notes}))
    quality = SHORTHAND.get(steps) or "(" + ",".join(DEGREES[s] for s in steps) + ")"
    bass = (c.bass - c.root) % 12
    return f"{ROOTS[c.root]}:{quality}" + (f"/{DEGREES[bass]}" if bass else "")


def to_chart(label: str) -> str:
    """A lead-sheet chord of GuitarSet as a chart writes it: 'C#:hdim7' -> 'C#m7b5'."""
    root, _, quality = label.partition(":")
    return root + CHART_SUFFIX[quality.split("/")[0] or "maj"]


def chord_class(label: str) -> tuple[int, int] | None:
    """(root, third) of a Harte label, the third as 3 or 4 semitones (0 when it has neither); None for no chord."""
    import mir_eval

    root, semitones, _ = mir_eval.chord.encode(label)
    if root < 0:
        return None
    return int(root), 3 if semitones[3] else 4 if semitones[4] else 0


def wrong_third(label: str) -> str | None:
    """The lead-sheet chord with its third swapped: 'A:maj' -> 'A:min', 'E:7' -> 'E:min7'. None when it has no plain third."""
    root, _, quality = label.partition(":")
    swap = {"maj": "min", "min": "maj", "7": "min7", "min7": "7"}
    return f"{root}:{swap[quality]}" if quality in swap else None


def relative(label: str) -> str | None:
    """The relative chord: 'C:maj' -> 'A:min', 'A:min' -> 'C:maj' (a 7 counts as major). None for other qualities."""
    root, _, quality = label.partition(":")
    if quality in ("maj", "7"):
        return f"{ROOTS[(ROOTS.index(root) - 3) % 12]}:min"
    if quality in ("min", "min7"):
        return f"{ROOTS[(ROOTS.index(root) + 3) % 12]}:maj"
    return None


CORRUPTIONS = {"third": wrong_third, "relative": relative}


# ---------------------------------------------------------------------------------------------------------------
# the data


def read_lead_sheet(jams_file: Path, played: bool = False) -> list[tuple[float, float, str]]:
    """The lead sheet's chords on the timeline, [(start, end, Harte label)], neighbours with the same chord joined.
    With `played`, GuitarSet's transcription of the chords as they were played instead."""
    doc = json.loads(Path(jams_file).read_text(encoding="utf-8"))
    chords = [a for a in doc["annotations"] if a["namespace"] == "chord"]
    # GuitarSet has two chord annotations: the lead sheet's, and the chords as played (transcribed, with a source)
    by_source = {bool(a["annotation_metadata"].get("data_source")): a for a in reversed(chords)}
    sheet = by_source.get(played, chords[0])
    out: list[tuple[float, float, str]] = []
    for o in sorted(sheet["data"], key=lambda o: o["time"]):
        start, end, label = float(o["time"]), float(o["time"]) + float(o["duration"]), str(o["value"])
        if out and out[-1][2] == label:
            out[-1] = (out[-1][0], end, label)
        else:
            out.append((start, end, label))
    return out


def find_excerpts(data: Path, players: tuple[str, ...]) -> list[dict]:
    """The comping excerpts of those players that have both a lead sheet and audio under `data`."""
    audio = {p.name.lower(): p for p in Path(data).rglob("*.wav")}
    out = []
    for jams_file in sorted(Path(data).rglob("*_comp.jams")):
        name = jams_file.name[: -len(".jams")]
        wav = audio.get(f"{name}_mic.wav".lower()) or audio.get(f"{name}.wav".lower())
        if name[:2] in players and wav:
            out.append({"id": name, "jams": str(jams_file), "audio": str(wav)})
    return out


def chart_text(labels: list[str], per_line: int = 4) -> str:
    """A one-section chart with those chords, `per_line` to a line."""
    names = [to_chart(x) for x in labels]
    lines = ["  ".join(names[i : i + per_line]) for i in range(0, len(names), per_line)]
    return "[Chorus]\n" + "\n".join(lines) + "\n"


def phrase(labels: list[str]) -> list[str] | None:
    """The phrase a sequence repeats whole, at least twice: [a, b, c, a, b, c] -> [a, b, c]. None when it does not."""
    n = len(labels)
    for p in range(2, n // 2 + 1):
        if n % p == 0 and all(labels[i] == labels[i % p] for i in range(n)):
            return labels[:p]
    return None


# ---------------------------------------------------------------------------------------------------------------
# metrics


def chord_scores(reference: list[tuple[float, float, str]], estimate: list[tuple[float, float, str]]) -> dict:
    """Seconds scored and seconds right under mir_eval's majmin and root comparisons."""
    import mir_eval

    ref_i = np.array([(a, b) for a, b, _ in reference])
    ref_l = [x for _, _, x in reference]
    est_i = np.array([(a, b) for a, b, _ in estimate]) if estimate else np.zeros((0, 2))
    est_l = [x for _, _, x in estimate]
    est_i, est_l = mir_eval.util.adjust_intervals(est_i, est_l, ref_i.min(), ref_i.max(), NO_CHORD, NO_CHORD)
    intervals, ref_l, est_l = mir_eval.util.merge_labeled_intervals(ref_i, ref_l, est_i, est_l)
    durations = mir_eval.util.intervals_to_durations(intervals)
    out = {}
    for metric in ("majmin", "root"):
        scores = getattr(mir_eval.chord, metric)(ref_l, est_l)
        out[metric] = [float(durations[scores > 0].sum()), float(durations[scores >= 0].sum())]
    return out


def changes(segments: list[tuple[float, float, str]]) -> list[float]:
    """The times where the chord changes its root or its third (A to A7 is no change, A to Am is)."""
    out = []
    for before, after in zip(segments[:-1], segments[1:], strict=True):
        if chord_class(before[2]) != chord_class(after[2]):
            out.append(after[0])
    return out


def deviations(truth: list[float], found: list[float]) -> list[float]:
    """For each true change, the seconds to the nearest change found (10 when none was found)."""
    return [min((abs(f - t) for f in found), default=10.0) for t in truth]


def overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def as_played(doubts: list[tuple[float, float, str]], played: list[tuple[float, float, str]]) -> int:
    """How many doubts hear the root and third the transcription has for most of their length: the player left the
    lead sheet there, and the doubt is true to the playing."""
    count = 0
    for d in doubts:
        seconds: dict[tuple[int, int] | None, float] = {}
        for p in played:
            seconds[chord_class(p[2])] = seconds.get(chord_class(p[2]), 0.0) + overlap(d[:2], p[:2])
        most = max(seconds, key=lambda c: seconds[c]) if seconds else None
        count += most is not None and seconds[most] > 0 and most == chord_class(d[2])
    return count


def score_doubts(doubts: list[tuple[float, float, str]], wrong: list[tuple[float, float, str]]) -> dict:
    """doubts: (start, end, Harte label heard); wrong: (start, end, the chord really played) where the chart is wrong.

    `true`: doubts with at least TRUE_SHARE of their length on a wrong chord. `found`: wrong chords with doubts over
    FOUND_SECONDS of them (or half, when shorter). `named`: found, by a doubt that hears the chord played (its root
    and third)."""
    true = 0
    for d in doubts:
        on_wrong = sum(overlap(d[:2], w[:2]) for w in wrong)
        true += on_wrong >= TRUE_SHARE * (d[1] - d[0]) and on_wrong > 0
    found = named = 0
    for w in wrong:
        need = min(FOUND_SECONDS, 0.5 * (w[1] - w[0]))
        over = [(overlap(d[:2], w[:2]), d) for d in doubts]
        if sum(o for o, _ in over) >= need:
            found += 1
            named += any(o > 0 and chord_class(d[2]) == chord_class(w[2]) for o, d in over)
    return {"doubts": len(doubts), "true": int(true), "wrong": len(wrong), "found": found, "named": named}


# ---------------------------------------------------------------------------------------------------------------
# the systems


def run_align(audio: str, chart: str | None) -> tuple[list[tuple[float, float, str]], list[tuple[float, float, str]]]:
    """ai-playalong with its defaults: the timeline and the doubts, in Harte's syntax."""
    from ai_playalong import align

    r = align(audio, chart)
    segments = [(g["start"], g["end"], to_harte(g["chord"])) for g in r["chords"]]
    doubts = [(d["start"], d["end"], to_harte(d["heard"])) for s in r["doubts"] for d in s["items"]]
    return segments, doubts


def dtw_chroma(audio: str) -> np.ndarray:
    import librosa

    from ai_playalong.aligner import HOP, SR, load

    return librosa.feature.chroma_cqt(y=load(audio), sr=SR, hop_length=HOP) + 1e-6


def dtw_align(chroma: np.ndarray, labels: list[str]) -> list[tuple[float, float, str]]:
    """The baseline: the chart as a row of chord templates of equal length, warped onto the chroma by plain DTW
    (cosine distance, the classic steps, no jumps, no silence)."""
    import librosa
    import mir_eval

    from ai_playalong.aligner import HOP, SR

    n = chroma.shape[1]
    per = max(1, n // len(labels))
    templates = []
    for label in labels:
        root, semitones, _ = mir_eval.chord.encode(label)
        templates.append(np.roll(semitones, root).astype(float) + 1e-6)
    row = np.repeat(np.array(templates).T, per, axis=1)
    _, path = librosa.sequence.dtw(X=row, Y=chroma, metric="cosine")
    owner = np.zeros(n, dtype=int)
    for i, j in path[::-1]:
        owner[j] = i // per
    edges = [0, *(np.flatnonzero(np.diff(owner)) + 1).tolist(), n]
    return [(a * HOP / SR, b * HOP / SR, labels[int(owner[a])]) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def disagreements(aligned: list[tuple[float, float, str]], recognised: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """The baseline for doubts: each stretch of an aligned chart where a chord recogniser mostly hears a chord with
    another root or third."""
    out = []
    for start, end, label in aligned:
        seconds: dict[tuple[int, int], float] = {}
        names = {}
        for r in recognised:
            c = chord_class(r[2])
            if c is not None:
                seconds[c] = seconds.get(c, 0.0) + overlap((start, end), r[:2])
                names[c] = r[2]
        if not seconds:
            continue
        heard = max(seconds, key=lambda c: seconds[c])
        if seconds[heard] > 0 and heard != chord_class(label):
            out.append((start, end, names[heard]))
    return out


# ---------------------------------------------------------------------------------------------------------------
# one excerpt


CONDITIONS = {"clean": {}, "noise": {"noise_db": 10.0}, "distortion": {"drive": 8.0}}


def worsened(excerpt: dict, condition: str, folder: str) -> dict:
    """The excerpt with its audio made worse as the condition says, written under `folder`."""
    import soundfile as sf

    from ai_playalong.aligner import SR, load
    from ai_playalong.synth import dirty

    y = dirty(load(excerpt["audio"]), **CONDITIONS[condition])
    target = Path(folder) / f"{excerpt['id']}.wav"
    sf.write(target, y / max(1.0, float(np.abs(y).max())), SR, subtype="PCM_16")
    return {**excerpt, "audio": str(target)}


def measure(excerpt: dict, madmom: str | None, runs: tuple[str, ...], condition: str = "clean") -> dict:
    """Everything measured on one excerpt, as sums that add up over excerpts."""
    if condition != "clean":
        with tempfile.TemporaryDirectory(prefix="ai-playalong-bench-") as folder:
            # madmom heard the clean recording, so its rows are left out
            return measure(worsened(excerpt, condition, folder), None, runs)
    sheet = read_lead_sheet(Path(excerpt["jams"]))
    played = read_lead_sheet(Path(excerpt["jams"]), played=True)
    labels = [x for _, _, x in sheet]
    truth_changes = changes(sheet)
    out: dict = {"id": excerpt["id"], "seconds": sheet[-1][1] - sheet[0][0]}

    def timeline(estimate: list[tuple[float, float, str]]) -> dict:
        return {**chord_scores(sheet, estimate), "edges": deviations(truth_changes, changes(estimate))}

    def false_doubts(doubts: list[tuple[float, float, str]]) -> dict:
        return {"false_doubts": len(doubts), "as_played": as_played(doubts, played), "doubt_seconds": sum(d[1] - d[0] for d in doubts)}

    recognised: dict[str, list[tuple[float, float, str]]] = {}
    if madmom:
        f = Path(madmom) / f"{excerpt['id']}.json"
        if f.is_file():
            for system, rows in json.loads(f.read_text(encoding="utf-8")).items():
                recognised[system] = [(float(a), float(b), str(x)) for a, b, x in rows]
    judge = recognised.get("madmom_cnn")
    chroma = dtw_chroma(excerpt["audio"]) if {"chart", "third", "relative"} & set(runs) else None

    if "detect" in runs:
        segments, _ = run_align(excerpt["audio"], None)
        out["detect"] = {"ai-playalong": timeline(segments), **{k: timeline(v) for k, v in recognised.items()}}
    if "chart" in runs:
        segments, doubts = run_align(excerpt["audio"], chart_text(labels))
        aligned = dtw_align(chroma, labels)
        out["chart"] = {
            "ai-playalong": {**timeline(segments), **false_doubts(doubts)},
            "dtw": timeline(aligned),
        }
        if judge:
            out["chart"]["dtw+madmom"] = false_doubts(disagreements(aligned, judge))
    if "once" in runs and (written := phrase(labels)):
        segments, doubts = run_align(excerpt["audio"], chart_text(written))
        out["once"] = {"ai-playalong": {**timeline(segments), **false_doubts(doubts)}}
    for kind, corrupt in CORRUPTIONS.items():
        if kind not in runs:
            continue
        ours = {"doubts": 0, "true": 0, "wrong": 0, "found": 0, "named": 0}
        base = dict(ours)
        for i, label in enumerate(labels):
            changed = corrupt(label)
            if changed is None:
                continue
            chart = [*labels[:i], changed, *labels[i + 1 :]]
            wrong = [sheet[i]]
            _, doubts = run_align(excerpt["audio"], chart_text(chart))
            for k, v in score_doubts(doubts, wrong).items():
                ours[k] += v
            if judge:
                for k, v in score_doubts(disagreements(dtw_align(chroma, chart), judge), wrong).items():
                    base[k] += v
        out[kind] = {"ai-playalong": ours, **({"dtw+madmom": base} if judge else {})}
    return out


def _measure(args: tuple) -> dict:
    return measure(*args)


# ---------------------------------------------------------------------------------------------------------------
# the summary


def _ratio(rows: list[dict], pick) -> float | None:
    pairs = [pick(r) for r in rows]
    pairs = [p for p in pairs if p is not None]
    total = sum(p[1] for p in pairs)
    return sum(p[0] for p in pairs) / total if total else None


def _with_interval(rows: list[dict], pick, rng: np.random.Generator) -> dict | None:
    """A ratio of sums over the excerpts, with the 95% interval of a bootstrap over excerpts."""
    value = _ratio(rows, pick)
    if value is None:
        return None
    draws = [_ratio([rows[i] for i in rng.integers(0, len(rows), len(rows))], pick) for _ in range(BOOTSTRAP)]
    low, high = np.percentile([d for d in draws if d is not None], [2.5, 97.5])
    return {"value": round(value, 3), "low": round(float(low), 3), "high": round(float(high), 3)}


def summarise(rows: list[dict], seed: int = 0) -> dict:
    """The numbers of a split from its excerpts' sums."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for run in ("detect", "chart", "once"):
        have = [r for r in rows if run in r]
        systems = sorted({s for r in have for s in r[run]})
        out[run] = {"excerpts": len(have)}
        for system in systems:
            some = [r for r in have if system in r[run]]
            s: dict = {}
            if "majmin" in some[0][run][system]:
                for metric in ("majmin", "root"):
                    s[metric] = _with_interval(some, lambda r, m=metric, sy=system, ru=run: tuple(r[ru][sy][m]), rng)
                edges = np.array([e for r in some for e in r[run][system]["edges"]])
                s["edge_ms"] = {
                    "median": round(float(np.median(edges)) * 1000),
                    "p90": round(float(np.percentile(edges, 90)) * 1000),
                    "within_100": round(float((edges <= 0.1).mean()), 3),
                    "changes": int(len(edges)),
                }
            if "false_doubts" in some[0][run][system]:
                minutes = sum(r["seconds"] for r in some) / 60
                raised = sum(r[run][system]["false_doubts"] for r in some)
                s["false_doubts"] = {
                    "per_minute": round(raised / minutes, 2),
                    "as_played": round(sum(r[run][system]["as_played"] for r in some) / raised, 3) if raised else None,
                    "share_of_time": round(sum(r[run][system]["doubt_seconds"] for r in some) / (minutes * 60), 3),
                    "excerpts_with_none": round(float(np.mean([r[run][system]["false_doubts"] == 0 for r in some])), 3),
                }
            out[run][system] = s
    for kind in CORRUPTIONS:
        have = [r for r in rows if kind in r]
        out[kind] = {"excerpts": len(have)}
        for system in sorted({s for r in have for s in r[kind]}):
            some = [r for r in have if system in r[kind]]
            out[kind][system] = {
                "wrong_chords": sum(r[kind][system]["wrong"] for r in some),
                "doubts": sum(r[kind][system]["doubts"] for r in some),
                "recall": _with_interval(some, lambda r, k=kind, sy=system: (r[k][sy]["found"], r[k][sy]["wrong"]), rng),
                "recall_named": _with_interval(some, lambda r, k=kind, sy=system: (r[k][sy]["named"], r[k][sy]["wrong"]), rng),
                "precision": _with_interval(some, lambda r, k=kind, sy=system: (r[k][sy]["true"], r[k][sy]["doubts"]), rng),
            }
    return out


def _source_state() -> dict:
    """Which code was measured: the package's version, the commit, and a hash of the sources that decide the result."""
    import ai_playalong

    package = Path(ai_playalong.__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("aligner.py", "chart.py", "chords.py"):
        digest.update((package / name).read_bytes().replace(b"\r\n", b"\n"))
    state = {"version": ai_playalong.__version__, "sources_sha256": digest.hexdigest()[:16]}
    try:
        root = package.parent.parent

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

        state["commit"] = git("rev-parse", "--short", "HEAD")
        state["uncommitted_changes"] = bool(git("status", "--porcelain", "--", "src"))
    except (OSError, subprocess.CalledProcessError):
        pass
    return state


def one_thread() -> None:
    """One thread for the linear algebra, in this process and in the workers it starts. A sum rounds differently
    when it is split between threads, and a doubt that sits right on its margin then comes and goes: with one
    thread the same code gives the same numbers on any machine. It also keeps eight processes on eight cores."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import threadpoolctl
    except ImportError:  # the variables above cover the workers; this process had already loaded its libraries
        return
    threadpoolctl.threadpool_limits(1)


def be_gentle() -> None:
    """A lowered priority (the worker processes inherit it), so a run on several cores leaves the machine usable."""
    try:
        if sys.platform == "win32":
            import ctypes

            below_normal = 0x4000
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
        else:
            os.nice(5)
    except (OSError, AttributeError):
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="the folder with GuitarSet's annotations and mono microphone audio")
    ap.add_argument("--split", required=True, choices=sorted(SPLITS))
    ap.add_argument("--out", required=True, type=Path, help="where the summary is written (JSON)")
    ap.add_argument("--detail", type=Path, help="where the per-excerpt sums are written (JSON)")
    ap.add_argument("--madmom", type=Path, help="the folder benchmarks/madmom_chords.py wrote")
    ap.add_argument("--runs", default="detect,chart,once,third,relative", help="which parts to run")
    ap.add_argument("--condition", default="clean", choices=sorted(CONDITIONS), help="make the audio worse first (see CONDITIONS)")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)), help="processes (default: up to 8)")
    ap.add_argument("--limit", type=int, help="only the first N excerpts (to try it out)")
    args = ap.parse_args(argv)

    excerpts = find_excerpts(args.data, SPLITS[args.split])[: args.limit]
    if not excerpts:
        print(f"no comping excerpt with audio under {args.data}", file=sys.stderr)
        return 2
    runs = tuple(r for r in args.runs.split(",") if r)
    started = time.time()
    jobs = [(e, str(args.madmom) if args.madmom else None, runs, args.condition) for e in excerpts]
    rows = []
    one_thread()
    if args.jobs <= 1:
        results = map(_measure, jobs)
    else:
        be_gentle()
        pool = ProcessPoolExecutor(max_workers=args.jobs)
        results = pool.map(_measure, jobs)
    for row in results:
        rows.append(row)
        print(f"{len(rows)} {len(excerpts)}", flush=True)
    import librosa
    import mir_eval

    summary = {
        "benchmark": "GuitarSet, comping excerpts, mono microphone",
        "protocol": PROTOCOL,
        "split": args.split,
        "condition": args.condition,
        "players": list(SPLITS[args.split]),
        "excerpts": len(rows),
        "minutes": round(sum(r["seconds"] for r in rows) / 60, 1),
        "ai-playalong": _source_state(),
        "with": {"numpy": np.__version__, "librosa": librosa.__version__, "mir_eval": mir_eval.__version__},
        "results": summarise(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    if args.detail:
        args.detail.parent.mkdir(parents=True, exist_ok=True)
        args.detail.write_text(json.dumps(rows) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(rows)} excerpts, {time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
