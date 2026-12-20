import numpy as np
import pytest

from ai_playalong.chords import VOCABULARY, VOCABULARY_VECTORS, parse_chord, template, transpose


@pytest.mark.parametrize(
    ("name", "notes", "bass"),
    [
        ("C", (0, 4, 7), 0),
        ("Am", (9, 0, 4), 9),
        ("G#m7/B", (8, 11, 3, 6), 11),
        ("Bbmaj7", (10, 2, 5, 9), 10),
        ("A7M", (9, 1, 4, 8), 9),
        ("A7+", (9, 1, 4, 8), 9),
        ("Bm7(b5)", (11, 2, 5, 9), 11),
        ("C\u00b0", (0, 3, 6), 0),
        ("Dsus4", (2, 7, 9), 2),
        ("Dsus2", (2, 4, 9), 2),
        ("D4", (2, 7, 9), 2),
        ("Cadd9", (0, 4, 7, 2), 0),
        ("C(9)", (0, 4, 7, 2), 0),
        ("C9", (0, 4, 7, 10, 2), 0),
        ("E5", (4, 11), 4),
        ("Caug", (0, 4, 8), 0),
        ("Cmaj", (0, 4, 7), 0),
        ("C-7", (0, 3, 7, 10), 0),
        ("D/F#", (2, 6, 9), 6),
    ],
)
def test_names_read_as_pitch_classes(name, notes, bass):
    c = parse_chord(name)
    assert c.notes == notes
    assert c.bass == bass


@pytest.mark.parametrize("name", ["", "H", "la", "x", None])
def test_not_a_chord(name):
    assert parse_chord(name) is None
    assert template(name) == (None, None)


def test_transpose_moves_the_slash_bass_too():
    assert transpose("G6/B", 2) == "A6/C#"
    assert transpose("Em", 2) == "F#m"
    assert transpose("C", -1) == "B"
    assert transpose("Db7", 12) == "C#7"
    assert transpose("A7/4", 2) == "B7/4"  # 7/4 is a suspension, not a bass note
    assert transpose("N", 3) == "N"
    assert transpose("G", 0) == "G"


def test_templates_are_unit_vectors_with_the_triad_heaviest():
    v, bass = template("G7")
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert bass == 7
    assert v[7] > v[11] > v[5]  # root, then the third, then the seventh


def test_the_vocabulary_is_five_qualities_on_twelve_roots():
    assert len(VOCABULARY) == 60 == VOCABULARY_VECTORS.shape[0]
    assert {"C", "Cm", "C7", "Cm7", "Cmaj7"} <= set(VOCABULARY)
