from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ai_playalong import align, read_chart
from ai_playalong.aligner import estimate_key, find_stem, split, viterbi
from ai_playalong.synth import SR, render, write_demo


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
            assert abs(g["start"] - x["start"]) < 0.35, (x, g)
            # the last chord rings on after the song's last beat
            assert abs(g["end"] - x["end"]) < 0.35 or x is demo["truth"][-1], (x, g)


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
    # neither the chart's F#m nor the next chord fits the G bar, so its end may come a half beat early
    assert abs(d["start"] - miss["start"]) < 0.35 and abs(d["end"] - miss["end"]) < 0.35
    assert d["heard"] == "G"
    # the chorus's 4th chord on the chart (Em, F#m with the capo), not a chord from another section
    assert d["reason"] == "the chart says F#m (the Em shape), the audio sounds like G"
    assert d["expected"] == "F#m"
    g = aligned["chords"][d["index"]]
    assert (g["chart_chord"], g["section"], g["line"]) == ("Em", "Chorus", 9)
    assert g["confidence"] < 0.82


def test_song_facts(aligned):
    assert aligned["key"]["name"] == "A"
    assert abs(aligned["tuning_cents"]) <= 10
    assert aligned["coverage"] > 0.95
    assert aligned["advice"] == [] and aligned["shift_check"]["best"] == 2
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
    # a guitar tuned a half step down plays the shapes a half step lower: Bb shapes sound A
    r = align(demo["stems"], "[Verse]\nBb F Gm Eb\n", transpose_by=-1)
    assert r["shift"] == -1 and chord_at(r, 1.0)["chord"] == "A" and chord_at(r, 1.0)["chart_chord"] == "Bb"


def test_silence_is_no_chord(tmp_path):
    stems, _ = render([("Verse", ["C", "G"])], bpm=120, beats_per_chord=4)
    pad = np.zeros(int(3 * SR))
    (tmp_path / "s").mkdir()
    for name, y in stems.items():
        sf.write(tmp_path / "s" / f"{name}.wav", np.concatenate([y, pad]), SR)
    r = align(tmp_path / "s", "C G")
    assert r["chords"][-1]["chord"] == "N"
    assert r["chords"][-1]["confidence"] is None and r["chords"][-1]["heard"] is None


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


def test_a_chart_file_and_a_chart_with_no_chords(demo, tmp_path):
    r = align(demo["stems"], Path(demo["chart"]))
    assert r["shift"] == 2 and chord_at(r, 1.0)["chord"] == "A"
    (tmp_path / "lyrics.txt").write_text("only lyrics\nno chords\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no chord could be read"):
        align(demo["stems"], Path(tmp_path / "lyrics.txt"))
    # a file name given as text is read as a chart, which has no chords: the error says to pass a Path
    with pytest.raises(ValueError, match="pass a Path"):
        align(demo["stems"], str(tmp_path / "lyrics.txt"))


def test_a_capo_left_out_is_noticed(demo):
    # the chart's shapes are for capo 2; aligned as if there were no capo, another key fits better
    r = align(demo["stems"], Path(demo["chart"]), capo=0)
    assert r["shift"] == 0
    assert r["shift_check"]["best"] == 2
    assert r["shift_check"]["fit"] > r["shift_check"]["fit_as_placed"]
    assert r["advice"] == ["the chart fits the audio better +2 semitones from where it was placed (capo 2?)"]


def test_short_or_silent_audio_is_an_error(tmp_path):
    (tmp_path / "s").mkdir()
    sf.write(tmp_path / "s" / "guitar.wav", np.zeros(SR * 5), SR)
    with pytest.raises(ValueError, match="silent"):
        align(tmp_path / "s")
    sf.write(tmp_path / "short.wav", 0.1 * np.sin(np.arange(SR) * 0.1), SR)
    with pytest.raises(ValueError, match="at least 2 s"):
        align(tmp_path / "short.wav")


def test_drums_that_come_in_late_and_an_out_of_tune_band(tmp_path):
    song = [("Intro", ["C", "Am"]), ("Verse", ["F", "G", "C", "Am", "F", "G"])]
    w = write_demo(tmp_path, song, chart="[Intro]\nC Am\n[Verse]\nF G C Am F G\n", bpm=88, detune=35, drums_from=5.5)
    r = align(w["stems"], Path(w["chart"]))
    assert 25 <= r["tuning_cents"] <= 45
    assert r["beats"][0] == 0.0
    for x in w["truth"]:
        g = chord_at(r, (x["start"] + x["end"]) / 2)
        assert g["chord"] == x["chord"], (x, g)
        assert abs(g["start"] - x["start"]) < 0.5 or x is w["truth"][0], (x, g)
    assert r["doubts"] == []


def test_chords_of_different_lengths_change_on_the_half_beat_grid(tmp_path):
    song = [("Verse", ["G", "D", "Em", "C", "G", "D", "C"])]
    w = write_demo(tmp_path, song, chart="G D Em C G D C\n", bpm=96, beats_per_chord=[4, 2, 2, 4, 4, 2, 6])
    r = align(w["stems"], Path(w["chart"]))
    for x in w["truth"]:
        g = chord_at(r, (x["start"] + x["end"]) / 2)
        assert g["chord"] == x["chord"], (x, g)
        assert abs(g["start"] - x["start"]) < 0.4 or x is w["truth"][0], (x, g)


def test_an_inversion_is_heard_as_its_chord_not_as_the_bass_note(tmp_path):
    song = [("Verse", ["G", "G/B", "C", "D/F#", "Em", "C", "D", "G"])]
    w = write_demo(tmp_path, song)
    r = align(w["stems"])
    for x in w["truth"]:
        g = chord_at(r, (x["start"] + x["end"]) / 2)
        assert g["chord"].split("/")[0] == x["chord"].split("/")[0], (x, g)
    # with the chart, the inversions are right where they are written: no doubt
    w2 = write_demo(tmp_path / "c", song, chart="G G/B C D/F# Em C D G\n")
    assert align(w2["stems"], Path(w2["chart"]))["doubts"] == []


def test_a_key_with_flats_is_written_with_flats(tmp_path):
    song = [("Verse", ["Eb", "Bb", "Cm", "Ab"] * 2)]
    w = write_demo(tmp_path, song, chart="Key: Eb\nEb Bb Cm Ab (2x)\n")
    r = align(w["stems"], Path(w["chart"]))
    assert r["key"]["name"] in ("Eb", "Cm")
    assert {g["chord"] for g in r["chords"] if g["chord"] != "N"} == {"Eb", "Bb", "Cm", "Ab"}
    r = align(w["stems"])
    assert {"Eb", "Bb", "Ab"} <= {g["chord"] for g in r["chords"]}


def test_the_newest_stem_wins_when_there_are_two(tmp_path):
    import os

    for i, ext in enumerate((".wav", ".mp3")):
        f = tmp_path / f"guitar{ext}"
        f.write_bytes(b"x")
        os.utime(f, (1_000_000 + i, 1_000_000 + i))
    assert find_stem(tmp_path, "guitar").suffix == ".mp3"
    assert find_stem(tmp_path, "bass") is None


def test_split_cuts_each_beat_in_equal_parts():
    assert split(np.array([0.0, 1.0, 3.0]), 2).tolist() == [0.0, 0.5, 1.0, 2.0, 3.0]
    assert split(np.array([0.0, 1.0]), 1).tolist() == [0.0, 1.0]


def test_viterbi_does_not_leave_a_section_in_the_middle_for_a_cheap_match():
    # section A = positions 0..3, section B starts at 4 with the chord the song plays at column 3
    s = np.full((6, 6), 0.1)
    for t, p in enumerate([0, 1, 2, 3, 3, 3]):
        s[p, t] = 1.0
    s[4, 2] = 1.3  # B's first chord fits the 3rd column a little better than A's 3rd position does
    assert viterbi(s, [0, 4], min_units=1).tolist()[:4] == [0, 1, 2, 3]


def test_a_colored_chord_is_no_doubt_but_the_wrong_third_is(tmp_path):
    song = [("Verse", ["E", "Asus2", "Bsus4", "Em", "A", "B"])]
    w = write_demo(tmp_path, song, chart="E A B E A B\n")
    r = align(w["stems"], Path(w["chart"]))
    items = [d for s in r["doubts"] for d in s["items"]]
    assert [(d["expected"], d["heard"]) for d in items] == [("E", "Em")]
    assert items[0]["margin"] >= 0.1
    assert [g["heard"] for g in r["chords"][1:3]] == ["Asus2", "Bsus4"]


@pytest.mark.parametrize(
    ("song", "chart", "missing"),
    [
        (["C", "G", "Am", "F"] * 2, "C  Am  F  (2x)", "G"),
        (["D", "G", "A", "Bm"] * 2, "D  A  Bm  (2x)", "G"),
    ],
)
def test_a_chord_the_chart_leaves_out_is_a_doubt(tmp_path, song, chart, missing):
    # the chord before it is held over two bars; the bar the chart lacks is found inside that stretch
    w = write_demo(tmp_path, [("Verse", song)], chart=chart + "\n")
    r = align(w["stems"], Path(w["chart"]))
    items = [d for s in r["doubts"] for d in s["items"]]
    bars = [x for x in w["truth"] if x["chord"] == missing]
    assert len(items) == len(bars)
    for d, x in zip(items, bars, strict=True):
        assert d["heard"] == missing
        assert abs(d["start"] - x["start"]) < 0.4 and abs(d["end"] - x["end"]) < 0.4


def test_the_charts_tuning_line_moves_what_the_shapes_sound(tmp_path):
    # a band a half step down: G D Em C shapes sound F# C# D#m B, and the chart says so in its tuning line
    song = [("Verse", ["F#", "C#", "D#m", "B"] * 2)]
    w = write_demo(tmp_path, song, chart="Tuning: Eb Ab Db Gb Bb Eb\nG D Em C (2x)\n")
    r = align(w["stems"], Path(w["chart"]))
    assert (r["capo"], r["tuning_offset"], r["shift"]) == (0, -1, -1)
    assert r["doubts"] == [] and r["advice"] == []
    assert chord_at(r, 1.0)["chord"] == "F#" and chord_at(r, 1.0)["chart_chord"] == "G"


def test_position_is_the_index_in_the_chart_sequence(demo):
    from ai_playalong import Chart, Section

    chart = Chart(None, 2, [Section("Verse", ["G", "nonsense", "D", "Em", "C"])])
    r = align(demo["stems"], chart)
    g = chord_at(r, 3.0)
    assert (g["chart_chord"], g["position"]) == ("D", 2) and chart.sequence[2].chord == "D"
    with pytest.raises(ValueError, match="none of the chart's chords"):
        align(demo["stems"], Chart(None, None, [Section("Verse", ["nonsense"])]))


def test_capo_without_a_chart_is_an_error(demo):
    with pytest.raises(ValueError, match="need a chart"):
        align(demo["stems"], capo=2)


def test_a_file_that_is_not_audio_says_which(tmp_path):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "GUITAR.WAV").write_bytes(b"not audio at all" * 100)
    with pytest.raises(ValueError, match="cannot read audio from .*GUITAR.WAV"):
        align(tmp_path / "s")
    (tmp_path / "song.m4a").write_bytes(b"\x00" * 1000)
    with pytest.raises(ValueError, match="convert other formats first"):
        align(tmp_path / "song.m4a")


def test_without_a_chart_unclear_chords_are_doubts(demo):
    r = align(demo["stems"], unclear_below=1.01)
    items = [d for s in r["doubts"] for d in s["items"]]
    assert len(items) == sum(g["chord"] != "N" for g in r["chords"])
    assert all(d["reason"] == "the chord is unclear in the audio" and d["margin"] is None for d in items)


def test_a_short_silence_joins_the_chord_before_it(tmp_path):
    stems, truth = render([("Verse", ["C", "G", "Am", "F"])], bpm=100, beats_per_chord=4)
    (tmp_path / "s").mkdir()
    gap = slice(int(3.9 * SR), int(4.1 * SR))  # a fifth of a second of nothing, inside the G bar
    for name, y in stems.items():
        y = y.copy()
        y[gap] = 0.0
        sf.write(tmp_path / "s" / f"{name}.wav", y, SR)
    r = align(tmp_path / "s", "C G Am F")
    assert [g["chord"] for g in r["chords"] if g["chord"] != "N"] == ["C", "G", "Am", "F"]
    assert "N" not in [g["chord"] for g in r["chords"][:-1]]


def test_the_tempo_is_not_rounded_to_a_frame(demo, aligned):
    assert 99.6 <= aligned["bpm"] <= 100.4


@pytest.mark.parametrize("bar", [2, 4, 6])
def test_a_wrong_chord_mid_section_is_a_doubt_where_it_is(tmp_path, bar):
    # the path may not rush through the rest of the section in slivers and come back to dodge it
    prog = ["C", "G", "Am", "F"] * 2
    w = write_demo(tmp_path, [("Verse", prog)])
    chart = list(prog)
    chart[bar] = {"C": "Am", "Am": "C"}[prog[bar]]
    r = align(w["stems"], "  ".join(chart))
    x = w["truth"][bar]
    items = [d for s in r["doubts"] for d in s["items"]]
    assert len(items) == 1
    (d,) = items
    assert d["heard"] == prog[bar] and d["start"] < x["end"] and d["end"] > x["start"]
    assert abs(d["start"] - x["start"]) < 0.35


def test_a_tag_the_chart_does_not_write_is_not_a_doubt(tmp_path):
    verse, chorus = ["C", "G", "Am", "F"] * 2, ["F", "G", "C", "Am", "F", "G", "C", "C"]
    song = [("Verse", verse), ("Chorus", chorus), ("Tag", chorus[4:]), ("Verse", verse)]
    w = write_demo(tmp_path, song, chart="[Verse]\nC  G  Am  F  (2x)\n\n[Chorus]\nF  G  C  Am\nF  G  C  C\n")
    r = align(w["stems"], Path(w["chart"]))
    assert r["doubts"] == []
    tag = [x for x in w["truth"] if x["section"] == "Tag"]
    assert chord_at(r, (tag[0]["start"] + tag[0]["end"]) / 2)["line"] == 6  # the chorus's second line, again


def test_a_capo_above_6_is_suggested_too(demo):
    # the demo sounds A E F#m D; D A Bm G are its shapes with the capo on the 7th fret
    r = align(demo["stems"], "D  A  Bm  G")
    assert r["advice"] == ["the chart fits the audio better -5 semitones from where it was placed (capo 7?)"]
