import numpy as np
import pytest

from ai_playalong.chords import (
    VOCABULARY,
    VOCABULARY_VECTORS,
    candidates,
    parse_chord,
    spell,
    template,
    transpose,
    uses_flats,
    variant_of,
)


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
        ("H7", (11, 3, 6, 9), 11),
        ("Am(9)", (9, 0, 4, 11), 9),
        ("A7(9)", (9, 1, 4, 7, 11), 9),
        ("E7(#9)", (4, 8, 11, 2, 7), 4),
        ("C6(9)", (0, 4, 7, 9, 2), 0),
        ("G7(13)", (7, 11, 2, 5, 4), 7),
        ("D/f#", (2, 6, 9), 6),
        ("Bm7(5-)", (11, 2, 5, 9), 11),
    ],
)
def test_names_read_as_pitch_classes(name, notes, bass):
    c = parse_chord(name)
    assert c.notes == notes
    assert c.bass == bass


@pytest.mark.parametrize("name", ["", "Q", "la", "x", None])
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
    assert transpose("D/f#", 2) == "E/G#"
    assert transpose("G", 0) == "G"


def test_templates_are_unit_vectors_with_the_triad_heaviest():
    v, bass = template("G7")
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert bass == 7
    assert v[7] > v[11] > v[5]  # root, then the third, then the seventh


def test_the_vocabulary_is_five_qualities_on_twelve_roots_and_the_triads_inverted():
    assert len(VOCABULARY) == 60 + 48 == VOCABULARY_VECTORS.shape[0]
    assert {"C", "Cm", "C7", "Cm7", "Cmaj7", "C/E", "C/G", "Cm/Eb", "Cm/G"} <= set(VOCABULARY)


def test_sevenths_and_inversions_pay_a_little_to_win():
    names, vectors, basses, penalties = candidates(["C", "C7", "C/E", "nonsense"])
    assert names == ["C", "C7", "C/E"]
    assert vectors.shape == (3, 12) and list(basses) == [0, 0, 4]
    assert penalties[0] == 0 < penalties[2] < penalties[1]


def test_spelling_follows_the_key():
    assert uses_flats("Eb") and uses_flats("Cm") and uses_flats("F")
    assert not uses_flats("F#") and not uses_flats("Gb")  # six sharps rather than six flats, as guitar charts do
    assert not uses_flats("E") and not uses_flats("Am") and not uses_flats(None)
    assert spell("G#m/D#", True) == "Abm/Eb"
    assert spell("Bb7", False) == "A#7"
    assert spell("N", True) == "N"


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("E", "Esus2", True),
        ("E", "Emaj7", True),
        ("E", "E/G#", True),
        ("Em", "Em7", True),
        ("Em", "Edim", True),
        ("E", "Em", False),
        ("E", "A", False),
        ("C/E", "Em", False),
        ("A7+", "Amaj7", True),
        ("E", "nonsense", False),
    ],
)
def test_variants_of_a_chord(a, b, same):
    assert variant_of(a, b) is same


def test_templates_take_only_chords():
    from ai_playalong.chords import read_chord, templates

    vectors, basses = templates(["G/B", "Em7"])
    assert vectors.shape == (2, 12) and basses.tolist() == [11, 4]
    assert read_chord("G/B").bass == 11
    with pytest.raises(ValueError, match="not a chord: 'lyrics'"):
        templates(["G", "lyrics"])
