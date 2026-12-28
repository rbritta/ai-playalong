"""The result's contract: what `align` returns is what `ai_playalong.result` declares, field by field."""

import json
import types
from pathlib import Path
from typing import Union, get_args, get_origin, get_type_hints, is_typeddict

import pytest

from ai_playalong import RESULT_VERSION, AlignResult, align
from ai_playalong.aligner import Parts, load_parts


def mismatches(value, declared, where="result") -> list[str]:
    """Where a value differs from its declared type: missing or extra fields, and values of another type."""
    if is_typeddict(declared):
        if not isinstance(value, dict):
            return [f"{where}: not a dict"]
        hints = get_type_hints(declared)
        out = [f"{where}: fields {sorted(set(value) ^ set(hints))}"] if set(value) != set(hints) else []
        return out + [m for k in hints if k in value for m in mismatches(value[k], hints[k], f"{where}.{k}")]
    if get_origin(declared) in (Union, types.UnionType):
        options = [mismatches(value, option, where) for option in get_args(declared)]
        return [] if any(not o for o in options) else min(options, key=len)
    if get_origin(declared) is list:
        if not isinstance(value, list):
            return [f"{where}: not a list"]
        return [m for i, v in enumerate(value) for m in mismatches(v, get_args(declared)[0], f"{where}[{i}]")]
    if declared is type(None):
        return [] if value is None else [f"{where}: {value!r} is not None"]
    # a bool is not a number here, and a float is a float (JSON writes 2.0, not 2)
    ok = type(value) is declared
    return [] if ok else [f"{where}: {value!r} is {type(value).__name__}, not {declared.__name__}"]


def test_the_checker_catches_what_it_should():
    good = {"name": "A", "correlation": 0.9, "margin": 0.1, "ambiguous": False}
    key = get_type_hints(AlignResult)["key"]
    assert mismatches(good, key) == []
    assert mismatches({**good, "margin": 1}, key) == ["result.margin: 1 is int, not float"]
    assert mismatches({**good, "ambiguous": 0}, key) == ["result.ambiguous: 0 is int, not bool"]
    assert mismatches({**good, "extra": 1}, key) == ["result: fields ['extra']"]
    assert mismatches({k: v for k, v in good.items() if k != "name"}, key) == ["result: fields ['name']"]
    assert mismatches({**good, "name": None, "correlation": None, "margin": None}, key) == []


@pytest.fixture(scope="module")
def quiet_start(tmp_path_factory):
    """A song whose first bars are silent, so the result has "N" stretches too."""
    import numpy as np
    import soundfile as sf

    from ai_playalong.synth import SR, render

    stems, _ = render([("Verse", ["E", "A", "B7", "E"])])
    f = tmp_path_factory.mktemp("quiet") / "song.wav"
    sf.write(f, np.concatenate([np.zeros(4 * SR), sum(stems.values()) / 2]), SR, subtype="PCM_16")
    return str(f)


def test_a_result_with_a_chart_is_what_the_contract_declares(aligned):
    assert mismatches(aligned, AlignResult) == []
    assert aligned["schema_version"] == RESULT_VERSION == 1
    assert aligned["doubts"] and aligned["shift_check"] is not None and aligned["capo"] == 2


def test_a_result_without_a_chart_is_what_the_contract_declares(demo, quiet_start):
    detected = align(demo["stems"], unclear_below=1.01)  # every chord a doubt
    assert mismatches(detected, AlignResult) == []
    assert detected["doubts"] and detected["shift_check"] is None and detected["capo"] is None
    silent = align(quiet_start, "[Verse]\nE A B7 E\n")
    assert mismatches(silent, AlignResult) == []
    assert silent["chords"][0]["chord"] == "N" and silent["chords"][0]["heard"] is None


def test_the_result_survives_json(aligned):
    assert json.loads(json.dumps(aligned, allow_nan=False)) == aligned


def test_a_forgotten_capo_fills_advice_within_the_contract(demo):
    r = align(demo["stems"], Path(demo["chart"]), capo=0)
    assert mismatches(r, AlignResult) == [] and r["advice"]


def test_load_parts_returns_what_it_declares(demo):
    parts = load_parts(demo["stems"])
    assert set(parts) == set(get_type_hints(Parts))
    assert parts["drums"] is not None and parts["bass"] is not None and parts["duration"] > 40
    mixed = load_parts(demo["song"])
    assert mixed["drums"] is None and mixed["bass"] is None and mixed["guitar"] is mixed["harmony"]
