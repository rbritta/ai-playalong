"""A chart that has a chord's third wrong (A for Am), on a guitar whose own overtones blur it: twenty partials to a
note, as a plucked string has, clean, through noise and through distortion."""

from pathlib import Path

import pytest

from ai_playalong import align
from ai_playalong.chords import other_third, third_swapped
from ai_playalong.synth import write_demo

SONG = ["A", "D", "F#m", "E", "A", "Bm", "E", "A"]
CONDITIONS = {"clean": {}, "noise": {"noise_db": 10.0}, "distortion": {"drive": 8.0}}


@pytest.fixture(scope="module", params=CONDITIONS)
def recording(request, tmp_path_factory):
    """The song on the string timbre, in each condition."""
    return write_demo(tmp_path_factory.mktemp(request.param), [("Verse", SONG)], timbre="string", **CONDITIONS[request.param])


def doubts(r) -> list[dict]:
    return [d for s in r["doubts"] for d in s["items"]]


def test_the_right_chart_raises_no_doubt(recording):
    assert doubts(align(recording["stems"], Path(recording["chart"]))) == []


@pytest.mark.parametrize("bar", [1, 2, 5])  # a major chord written minor, a minor one written major, another minor
def test_a_wrong_third_is_a_doubt_on_its_bar(recording, bar):
    wrong = other_third(SONG[bar])
    chart = "[Verse]\n" + "  ".join([*SONG[:bar], wrong, *SONG[bar + 1 :]]) + "\n"
    found = doubts(align(recording["stems"], chart))
    truth = recording["truth"][bar]
    assert [(d["expected"], d["heard"]) for d in found] == [(wrong, SONG[bar])]
    assert abs(found[0]["start"] - truth["start"]) < 0.35 and abs(found[0]["end"] - truth["end"]) < 0.35


def test_the_other_third_of_a_chord():
    assert [other_third(x) for x in ("A", "Am", "E7", "Em7", "F#m7/A", "Bb/D")] == ["Am", "A", "Em7", "E7", "F#7", "Bbm"]
    # nothing to swap in a chord with no third, or with both, or in what is not a chord
    assert [other_third(x) for x in ("Asus4", "A5", "E7#9", "lyrics")] == [None, None, None, None]


def test_a_chord_against_itself_with_the_other_third():
    twin, own, moved = third_swapped("E7")
    # only the weight of the third moves, from G# to G: the root, the fifth and the seventh stay as they were
    assert twin == "Em7" and own[8] > 0 and own[7] == 0
    assert (moved[7], moved[8]) == (own[8], own[7])
    assert [k for k in range(12) if own[k] != moved[k]] == [7, 8]
    assert third_swapped("Asus4") is None
