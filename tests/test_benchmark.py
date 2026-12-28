"""The GuitarSet benchmark's own parts, on synthesized audio: nothing here reads GuitarSet or runs madmom."""

import json
import sys
from pathlib import Path

import mir_eval
import pytest
import soundfile as sf

from ai_playalong.chords import VARIANTS, VOCABULARY
from ai_playalong.synth import SR, render

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import guitarset as gs  # noqa: E402


def test_chord_names_go_to_harte_and_mir_eval_reads_them():
    assert gs.to_harte("F#m7/A") == "F#:min7/b3"
    assert gs.to_harte("Bb") == "A#:maj"
    assert gs.to_harte("G/B") == "G:maj/3"
    assert gs.to_harte("C#m7b5") == "C#:hdim7"
    assert gs.to_harte("Eadd9") == "E:(1,2,3,5)"
    assert gs.to_harte("N") == "N" and gs.to_harte(None) == "N"
    for name in [*VOCABULARY, *("E" + q for q in VARIANTS), "A5", "D7sus4", "C9"]:
        root, semitones, _ = mir_eval.chord.encode(gs.to_harte(name))
        assert root >= 0 and semitones[0] == 1, name


def test_lead_sheet_chords_as_a_chart_writes_them():
    assert [gs.to_chart(x) for x in ("D#:maj", "E:min", "A:7", "C#:hdim7")] == ["D#", "Em", "A7", "C#m7b5"]
    assert gs.chart_text(["A:maj", "E:7", "F#:min", "D:maj", "A:maj"]) == "[Chorus]\nA  E7  F#m  D\nA\n"


def test_a_chord_made_wrong():
    assert gs.wrong_third("A:maj") == "A:min" and gs.wrong_third("E:7") == "E:min7" and gs.wrong_third("B:min") == "B:maj"
    assert gs.wrong_third("C#:hdim7") is None
    assert gs.relative("C:maj") == "A:min" and gs.relative("A:min") == "C:maj" and gs.relative("G:7") == "E:min"
    assert gs.relative("C#:hdim7") is None
    assert gs.chord_class("E:min7") == (4, 3) and gs.chord_class("E:7") == (4, 4) and gs.chord_class("N") is None


def test_the_phrase_a_sequence_repeats():
    assert gs.phrase(["a", "b", "c", "a", "b", "c"]) == ["a", "b", "c"]
    assert gs.phrase(["a", "b", "a", "b", "a", "b"]) == ["a", "b"]
    assert gs.phrase(["a", "b", "c", "a", "b"]) is None
    assert gs.phrase(["a", "b", "c", "d"]) is None


def test_changes_ignore_a_seventh_and_deviations_take_the_nearest():
    segments = [(0.0, 2.0, "A:maj"), (2.0, 4.0, "A:7"), (4.0, 6.0, "A:min"), (6.0, 8.0, "D:maj")]
    assert gs.changes(segments) == [4.0, 6.0]
    assert gs.deviations([4.0, 6.0], [3.9, 7.0, 6.05]) == pytest.approx([0.1, 0.05])
    assert gs.deviations([4.0], []) == [10.0]


def test_chord_scores_are_seconds_right_over_seconds_scored():
    reference = [(0.0, 4.0, "A:maj"), (4.0, 8.0, "C#:hdim7"), (8.0, 12.0, "E:min")]
    estimate = [(0.0, 3.0, "A:7"), (3.0, 8.0, "C#:min"), (8.0, 12.0, "E:maj")]
    s = gs.chord_scores(reference, estimate)
    # the half-diminished chord is outside majmin; A7 counts for A; E for E minor is a right root and a wrong chord
    assert s["majmin"] == pytest.approx([3.0, 8.0])
    assert s["root"] == pytest.approx([11.0, 12.0])
    # an estimate that stops early is silent for the rest
    assert gs.chord_scores(reference, [(0.0, 2.0, "A:maj")])["majmin"] == pytest.approx([2.0, 8.0])


def test_doubts_are_scored_against_the_chords_the_chart_has_wrong():
    wrong = [(10.0, 14.0, "G:maj")]
    hit = gs.score_doubts([(10.5, 12.0, "G:maj"), (20.0, 21.0, "C:maj")], wrong)
    assert hit == {"doubts": 2, "true": 1, "wrong": 1, "found": 1, "named": 1}
    # found, but the doubt hears another chord
    assert gs.score_doubts([(10.0, 14.0, "E:min")], wrong)["named"] == 0
    # a sliver over the wrong chord does not find it, and a doubt mostly elsewhere is not true
    assert gs.score_doubts([(9.0, 10.2, "G:maj")], wrong) == {"doubts": 1, "true": 0, "wrong": 1, "found": 0, "named": 0}
    assert gs.score_doubts([], wrong)["found"] == 0
    # a short wrong chord is found by half of it
    assert gs.score_doubts([(10.0, 10.3, "G:maj")], [(10.0, 10.6, "G:maj")])["found"] == 1


def test_disagreements_between_a_recogniser_and_an_aligned_chart():
    aligned = [(0.0, 4.0, "A:maj"), (4.0, 8.0, "E:min"), (8.0, 12.0, "D:maj")]
    recognised = [(0.0, 4.5, "A:maj"), (4.5, 8.0, "G:maj"), (8.0, 12.0, "N")]
    assert gs.disagreements(aligned, recognised) == [(4.0, 8.0, "G:maj")]


@pytest.fixture(scope="module")
def tiny_guitarset(tmp_path_factory):
    """Two synthesized excerpts laid out as GuitarSet is: a lead sheet in JAMS and the audio, one player per split."""
    root = tmp_path_factory.mktemp("guitarset")
    songs = {
        "00_Rock1-100-A_comp": ["A", "E", "F#m", "D", "A", "E", "F#m", "D"],
        "03_Rock2-100-C_comp": ["C", "Am", "F", "G7", "C", "Am", "F", "G7"],
    }
    for name, chords in songs.items():
        stems, truth = render([("Chorus", chords)], beats_per_chord=4)
        sf.write(root / f"{name}_mic.wav", sum(stems.values()) / 2, SR, subtype="PCM_16")
        sheet = [{"time": x["start"], "duration": x["end"] - x["start"], "value": gs.to_harte(x["chord"])} for x in truth]
        played = [{**o, "value": o["value"] + "/1"} for o in sheet]
        doc = {
            "annotations": [
                {"namespace": "chord", "annotation_metadata": {"data_source": ""}, "data": sheet},
                {"namespace": "chord", "annotation_metadata": {"data_source": "transcribed"}, "data": played},
            ]
        }
        (root / f"{name}.jams").write_text(json.dumps(doc), encoding="utf-8")
    return root


def test_the_lead_sheet_is_read_and_the_split_is_by_player(tiny_guitarset):
    (calibration,) = gs.find_excerpts(tiny_guitarset, gs.SPLITS["calibration"])
    (test,) = gs.find_excerpts(tiny_guitarset, gs.SPLITS["test"])
    assert calibration["id"].startswith("00_") and test["id"].startswith("03_")
    assert not set(gs.SPLITS["calibration"]) & set(gs.SPLITS["test"])
    sheet = gs.read_lead_sheet(Path(test["jams"]))
    assert [x for _, _, x in sheet] == ["C:maj", "A:min", "F:maj", "G:7", "C:maj", "A:min", "F:maj", "G:7"]
    assert sheet[0][:2] == (0.0, 2.4)


def test_plain_dtw_puts_a_chart_on_a_clean_song(tiny_guitarset):
    (e,) = gs.find_excerpts(tiny_guitarset, gs.SPLITS["test"])
    sheet = gs.read_lead_sheet(Path(e["jams"]))
    aligned = gs.dtw_align(gs.dtw_chroma(e["audio"]), [x for _, _, x in sheet])
    right, scored = gs.chord_scores(sheet, aligned)["majmin"]
    assert right / scored > 0.9


def test_the_whole_benchmark_runs_on_a_tiny_set(tiny_guitarset, tmp_path):
    madmom = tmp_path / "madmom"
    madmom.mkdir()
    (e,) = gs.find_excerpts(tiny_guitarset, gs.SPLITS["test"])
    # a recogniser that hears the lead sheet itself
    rows = [[a, b, x] for a, b, x in gs.read_lead_sheet(Path(e["jams"]))]
    (madmom / f"{e['id']}.json").write_text(json.dumps({"madmom_cnn": rows}), encoding="utf-8")
    out, detail = tmp_path / "summary.json", tmp_path / "detail.json"
    args = ["--data", str(tiny_guitarset), "--split", "test", "--out", str(out), "--detail", str(detail)]
    assert gs.main([*args, "--madmom", str(madmom), "--jobs", "1"]) == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["split"] == "test" and summary["excerpts"] == 1 and summary["protocol"] == gs.PROTOCOL
    assert set(summary["ai-playalong"]) >= {"version", "sources_sha256"}
    r = summary["results"]
    assert r["detect"]["ai-playalong"]["majmin"]["value"] > 0.9
    assert r["detect"]["madmom_cnn"]["majmin"]["value"] == 1.0
    assert r["chart"]["ai-playalong"]["majmin"]["value"] > 0.9
    assert r["chart"]["ai-playalong"]["false_doubts"]["per_minute"] == 0
    assert r["chart"]["ai-playalong"]["edge_ms"]["changes"] == 7
    assert r["chart"]["dtw"]["majmin"]["value"] > 0.9
    # the phrase is played twice, so the chart written once is measured too
    assert r["once"]["excerpts"] == 1 and r["once"]["ai-playalong"]["majmin"]["value"] > 0.9
    # every chord of the chart was made wrong once: eight thirds, eight relatives
    assert r["third"]["ai-playalong"]["wrong_chords"] == 8 and r["relative"]["ai-playalong"]["wrong_chords"] == 8
    # how many are found is the aligner's business (test_align.py); here, that they are counted and add up
    for kind in ("third", "relative"):
        ours = r[kind]["ai-playalong"]
        assert 0 <= ours["recall"]["value"] <= 1 and ours["recall_named"]["value"] <= ours["recall"]["value"]
        # no doubt at all leaves the precision undefined
        assert ours["precision"] is None or ours["precision"]["low"] <= ours["precision"]["value"] <= ours["precision"]["high"]
    # a recogniser that hears the lead sheet disagrees with the chart exactly where the chart is wrong
    assert r["relative"]["dtw+madmom"]["recall"]["value"] >= 0.75 and r["relative"]["dtw+madmom"]["precision"]["value"] >= 0.75
    assert len(json.loads(detail.read_text(encoding="utf-8"))) == 1


def test_a_doubt_the_transcription_bears_out():
    played = [(0.0, 2.0, "A:min/1"), (2.0, 4.0, "D:7")]
    # the first doubt hears what was played for most of its length, the second does not, the third only its root
    assert gs.as_played([(0.0, 2.2, "A:min"), (1.5, 2.3, "D:maj"), (2.0, 4.0, "D:min")], played) == 1
    assert gs.as_played([(0.0, 2.0, "A:min")], []) == 0


def test_the_benchmark_through_noise_and_the_report(tiny_guitarset, tmp_path):
    import report

    out = {}
    for condition in ("clean", "noise"):
        out[condition] = tmp_path / f"{condition}.json"
        args = ["--data", str(tiny_guitarset), "--split", "test", "--out", str(out[condition]), "--jobs", "1"]
        assert gs.main([*args, "--runs", "chart,third,relative", "--condition", condition]) == 0
    clean, noise = (json.loads(out[c].read_text(encoding="utf-8")) for c in ("clean", "noise"))
    assert (clean["condition"], noise["condition"]) == ("clean", "noise")
    assert noise["results"]["chart"]["ai-playalong"]["majmin"]["value"] > 0.9
    assert noise["results"]["detect"] == {"excerpts": 0}  # only the parts asked for
    # a right chart on a clean synthesized song: no doubt, so no share of them to bear out
    assert clean["results"]["chart"]["ai-playalong"]["false_doubts"]["as_played"] is None
    # the audio was made worse: the wrong thirds are harder to find, or as hard
    assert noise["results"]["third"]["ai-playalong"]["recall"]["value"] <= clean["results"]["third"]["ai-playalong"]["recall"]["value"]
    # two summaries of one version: the second is named by where its code is
    table = report.report([clean, noise])
    assert f"| ai-playalong {clean['ai-playalong']['version']} |" in table and "| ai-playalong at " in table
    lines = report.conditions([clean, noise]).splitlines()
    assert [x.split("|")[1].strip() for x in lines[2:]] == ["clean", "noise"]


def test_no_data_is_an_error_not_an_empty_result(tmp_path, capsys):
    assert gs.main(["--data", str(tmp_path), "--split", "test", "--out", str(tmp_path / "x.json")]) == 2
    assert "no comping excerpt" in capsys.readouterr().err
