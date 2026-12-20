from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ai_playalong import align, read_chart
from ai_playalong.aligner import estimate_key, viterbi
from ai_playalong.synth import SR, render


def chord_at(result: dict, t: float) -> dict:
    return next(g for g in result["chords"] if g["start"] <= t < g["end"])


def test_every_chord_lands_where_the_song_plays_it(demo, aligned):
    assert aligned["with_chart"] is True
    assert aligned["shift"] == 2  # the chart's own "Capo 2"
    missing = [x for x in demo["truth"] if x["chord"] == "G"]  # the chorus's last chord is not on the chart
    for x in demo["truth"]:
        if x in missing:
            continue
        g = chord_at(aligned, (x["start"] + x["end"]) / 2)
        assert g["chord"] == x["chord"], (x, g)
        # a chord's edges fall within a beat of the truth, except between two equal chords, where any edge fits
        neighbours = [y["chord"] for y in demo["truth"] if abs(y["end"] - x["start"]) < 0.01 or abs(y["start"] - x["end"]) < 0.01]
        if x["chord"] not in neighbours:
            assert abs(g["start"] - x["start"]) < 0.7, (x, g)
            # the last chord rings on after the song's last beat
            assert abs(g["end"] - x["end"]) < 0.7 or x is demo["truth"][-1], (x, g)


def test_the_chart_chord_and_its_shape_are_both_kept(aligned):
    g = chord_at(aligned, 1.0)
    assert (g["chord"], g["chart_chord"], g["section"]) == ("A", "G", "Verse")
    # the last verse is not written again on the chart: the aligner jumped back to the verse
    assert chord_at(aligned, 30.0)["section"] == "Verse"


def test_the_chord_the_chart_lacks_is_the_one_doubt(demo, aligned):
    (miss,) = [x for x in demo["truth"] if x["chord"] == "G"]
    items = [d for s in aligned["doubts"] for d in s["items"]]
    assert len(items) == 1
    (d,) = items
    assert abs(d["start"] - miss["start"]) < 0.7 and abs(d["end"] - miss["end"]) < 0.7
    assert d["heard"] == "G"
    assert d["reason"].startswith("the chart says ") and d["reason"].endswith("the audio sounds like G")
    assert aligned["chords"][d["index"]]["confidence"] < 0.82


def test_song_facts(aligned):
    assert aligned["key"]["name"] == "A"
    assert 95 <= aligned["bpm"] <= 105
    assert abs(aligned["tuning_cents"]) <= 10
    assert aligned["coverage"] > 0.95
    assert aligned["beats"][0] == 0.0 and aligned["beats"][-1] == pytest.approx(aligned["duration"], abs=0.06)


def test_without_a_chart_the_chords_are_detected(demo):
    r = align(demo["stems"])
    assert r["with_chart"] is False and r["shift"] == 0
    hits = sum(chord_at(r, (x["start"] + x["end"]) / 2)["chord"] == x["chord"] for x in demo["truth"])
    assert hits == len(demo["truth"])
    assert all(g["chart_chord"] is None and g["section"] is None for g in r["chords"])


def test_one_mixed_file_works_too(demo):
    r = align(demo["song"], read_chart(Path(demo["chart"]).read_text(encoding="utf-8")))
    ok = sum(chord_at(r, (x["start"] + x["end"]) / 2)["chord"] == x["chord"] for x in demo["truth"])
    assert ok >= len(demo["truth"]) - 1


def test_capo_and_transpose_override_the_chart(demo, tmp_path):
    # the same chart written in the key that sounds (no capo) aligns the same with capo=0
    chart = read_chart(Path(demo["chart"]).read_text(encoding="utf-8")).transposed(2)
    chart.capo = None
    r = align(demo["stems"], chart, capo=0)
    assert r["shift"] == 0
    assert chord_at(r, 1.0)["chord"] == "A"
    # a guitar tuned a half step down plays the shapes a half step lower
    r = align(demo["stems"], "[Verse]\nG# D# Fm C#\n", transpose_by=1)
    assert r["shift"] == 1 and chord_at(r, 1.0)["chart_chord"] == "G#"


def test_silence_is_no_chord(tmp_path):
    stems, _ = render([("Verse", ["C", "G"])], bpm=120, beats_per_chord=4)
    pad = np.zeros(int(3 * SR))
    (tmp_path / "s").mkdir()
    for name, y in stems.items():
        sf.write(tmp_path / "s" / f"{name}.wav", np.concatenate([y, pad]), SR)
    r = align(tmp_path / "s", "C G")
    assert r["chords"][-1]["chord"] == "N"
    assert r["chords"][-1]["confidence"] is None


def test_a_silent_guitar_stem_falls_back_to_the_harmony(demo, tmp_path, recwarn):
    # what Demucs does with a synthesized guitar: the chords end up in "other"
    (tmp_path / "s").mkdir()
    y, sr = sf.read(Path(demo["stems"]) / "guitar.wav")
    sf.write(tmp_path / "s" / "other.wav", y, sr)
    sf.write(tmp_path / "s" / "guitar.wav", np.zeros_like(y), sr)
    r = align(tmp_path / "s")
    assert r["key"]["name"] == "A"
    assert not [w for w in recwarn if "tuning" in str(w.message)]


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="no such file"):
        align(tmp_path / "nothing")
    (tmp_path / "stems").mkdir()
    sf.write(tmp_path / "stems" / "drums.wav", np.zeros(SR), SR)
    with pytest.raises(FileNotFoundError, match="no guitar stem"):
        align(tmp_path / "stems")


def test_viterbi_jumps_back_to_a_section_start():
    # positions 0,1 (section A) then 2 (section B); the beats play 0 0 1 1 2 2 0 0
    want = [0, 0, 1, 1, 2, 2, 0, 0]
    s = np.full((3, len(want)), 0.1)
    for t, p in enumerate(want):
        s[p, t] = 1.0
    assert viterbi(s, [0, 2]).tolist() == want


def test_estimate_key_from_a_c_major_scale():
    chroma = np.zeros((12, 8))
    for p in (0, 2, 4, 5, 7, 9, 11):
        chroma[p] = 1.0
    chroma[0] += 1.0
    chroma[7] += 0.5
    assert estimate_key(chroma)["name"] == "C"
