import pytest

from ai_playalong.chart import Slot, chord_line, decode_chart, is_chord, read_chart, read_chart_file, tuning_offset

CHART = """Key: E
[Intro] E  B  C#m  A7+ (2x)

[Verse]
E          B
a line of lyrics
F#m7  G#m  A

[Chorus]
E     D       A    Am
la la la
"""


def test_sections_in_order_with_repeats_and_the_key():
    c = read_chart(CHART + "\n[Solo]\ne|---0---|\nB|-0-----|\nG/B  Bsus4  C\u00b0\n")
    assert c.key == "E"
    assert c.capo is None
    assert [s.name for s in c.sections] == ["Intro", "Verse", "Chorus", "Solo"]
    assert c.sections[0].chords == ["E", "B", "C#m", "A7+"] * 2
    assert c.sections[1].chords == ["E", "B", "F#m7", "G#m", "A"]
    assert c.sections[3].chords == ["G/B", "Bsus4", "C\u00b0"]
    assert c.sequence[:2] == [Slot("E", "Intro", 2), Slot("B", "Intro", 2)]
    assert c.sequence[2].chord == "C#m" and c.sequence[7].line == 2
    assert [s.line for s in c.sequence[8:13]] == [5, 5, 7, 7, 7]
    assert len(c.sequence) == 8 + 5 + 4 + 3


def test_lyrics_only_has_no_chords():
    assert read_chart("just lyrics here\nnothing to play").sections == []
    assert read_chart("").sections == []


def test_a_lyric_line_with_a_word_that_is_a_chord_is_still_lyrics():
    assert chord_line("A day in the life") is None
    assert chord_line("Am  G  (x2)") == ["Am", "G"]
    assert chord_line("e|--0--2--|") is None


def test_bar_lines_beat_slashes_and_the_repeat_sign():
    assert chord_line("| G / / / | D . . . | % | C |") == ["G", "D", "D", "C"]
    assert chord_line("G - - - C") == ["G", "C"]
    assert chord_line("N.C.  G  D") == ["G", "D"]


def test_sharp_and_flat_signs_are_read():
    assert chord_line("F\u266fm  B\u266d") == ["F#m", "Bb"]


def test_capo_and_x2():
    c = read_chart("Capo: 3rd fret\n\nG  D  x2\n")
    assert c.capo == 3
    assert c.sections[0].chords == ["G", "D", "G", "D"]


@pytest.mark.parametrize(
    ("line", "capo"),
    [
        ("Capo 2", 2),
        ("capo on the 5th fret", 5),
        ("CAPO: 7", 7),
        ("Capo: none (tune down 1/2 step)", None),
        ("Capodanno 2020", None),
        ("Capo 20", None),
    ],
)
def test_the_capo_line_in_its_usual_spellings(line, capo):
    assert read_chart(f"{line}\nG  D\n").capo == capo


def test_key_with_a_sharp_and_a_tuning_line():
    c = read_chart("Key: F#\nTuning: Eb Ab Db Gb Bb Eb\n\nF#  B\n")
    assert c.key == "F#"
    assert c.tuning == "Eb Ab Db Gb Bb Eb"
    assert c.sections[0].chords == ["F#", "B"]


def test_unnamed_blocks_end_at_a_blank_line_and_repeated_names_get_a_number():
    c = read_chart("G  C\n\nD  Em\n\n[Chorus]\nC D\n\n[Chorus]\nC D\n")
    assert [s.name for s in c.sections] == ["Part 1", "Part 2", "Chorus", "Chorus 2"]


def test_a_labelled_intro_keeps_its_tablature_but_ends_before_the_verse():
    text = "Intro: \nE  B\ne|--0--|\nB|--0--|\n\nE|--2--|\n\nC#m  A\nlyrics of the verse\n"
    c = read_chart(text)
    assert [s.name for s in c.sections] == ["Intro", "Part 1"]
    assert c.sections[0].chords == ["E", "B"]
    assert c.sections[1].chords == ["C#m", "A"]


def test_a_labelled_section_takes_the_chords_on_its_own_line():
    c = read_chart("Chorus: G D Em C\nVerse 2: Am F\nOutro: C\n")
    assert [s.name for s in c.sections] == ["Chorus", "Verse 2", "Outro"]
    assert c.sections[0].chords == ["G", "D", "Em", "C"]
    assert c.sections[1].chords == ["Am", "F"]


def test_a_repeat_in_the_section_name_plays_the_whole_section_again():
    c = read_chart("[Chorus (2x)]\nG  D\nlyrics\nEm  C\n\nChorus x2:\nA E\n")
    assert c.sections[0].chords == ["G", "D", "Em", "C"] * 2
    assert c.sections[1].name == "Chorus 2" and c.sections[1].chords == ["A", "E"] * 2


def test_labels_in_other_languages_and_lines_that_are_information():
    c = read_chart("Strophe:\nG  D\n\nEstribillo (2x): Em C\nTempo: 92\nHe said: hello\nTonart: A\n")
    assert [s.name for s in c.sections] == ["Strophe", "Estribillo"]
    assert c.sections[1].chords == ["Em", "C"] * 2
    assert c.notes == ["Tempo: 92", "Tonart: A"]


def test_chordpro():
    text = "{title: Song}\n{key: D}\n{capo: 2}\n{start_of_verse}\n[D]Hello [A/C#]there [Bm]friend\n{end_of_verse}\n"
    text += "{soc}\n[G]la [D]la\n{eoc}\n{start_of_tab}\n[G]--0--\n{end_of_tab}\n{c: Bridge}\n[Em]oh\n"
    c = read_chart(text)
    assert (c.key, c.capo) == ("D", 2)
    assert [s.name for s in c.sections] == ["Verse", "Chorus", "Bridge"]
    assert c.sections[0].chords == ["D", "A/C#", "Bm"]
    assert c.sections[1].chords == ["G", "D"]


def test_a_bracket_with_a_chord_is_not_a_section():
    c = read_chart("[Verse]\n[G]  [D]\n")
    assert [s.name for s in c.sections] == ["Verse"]
    assert c.sections[0].chords == ["G", "D"]


def test_loose_parentheses_and_invisible_characters():
    c = read_chart("[Intro]\n( D5(9)/C  G6/B  D )\u200b\n")
    assert c.sections[0].chords == ["D5(9)/C", "G6/B", "D"]


def test_transposed_and_as_a_dict():
    c = read_chart("Key: G\n[Verse]\nG  D/F#  Em\n")
    t = c.transposed(2)
    assert t.key == "A"
    assert t.sections[0].chords == ["A", "E/G#", "F#m"]
    assert t.sequence[0].line == 3
    assert c.to_dict() == {
        "key": "G",
        "capo": None,
        "tuning": None,
        "sections": [{"name": "Verse", "chords": ["G", "D/F#", "Em"], "lines": [3, 3, 3]}],
        "notes": [],
    }


def test_a_chart_built_in_code_has_no_lines():
    from ai_playalong import Chart, Section

    c = Chart("E", None, [Section("Verse", ["E", "B"])])
    assert c.sequence == [Slot("E", "Verse", None), Slot("B", "Verse", None)]


def test_what_counts_as_a_chord():
    for ok in ["C", "C#m7", "Bb", "Fmaj7", "Gsus4", "D/F#", "A7+", "E7(9)", "Cdim", "F#m7(b5)", "H7"]:
        assert is_chord(ok), ok
    for no in ["Day", "And", "the", "Go", "C1234", "Hm7x"]:
        assert not is_chord(no), no


@pytest.mark.parametrize(
    ("line", "chords"),
    [
        ("|: G | D | Em | C :|", ["G", "D", "Em", "C"] * 2),
        ("||: G D :|| x3", ["G", "D"] * 3),
        ("G ---- D ---- Em ---- C", ["G", "D", "Em", "C"]),
        ("G  D/f#  Em", ["G", "D/f#", "Em"]),
        ("G  D  (palm mute)  Em", ["G", "D", "Em"]),
        ("am  em  G  C", ["Am", "Em", "G", "C"]),
        ("am  F  G  E7", ["Am", "F", "G", "E7"]),
        ("G  em  boa  hora", None),
        ("e|--0--2--|", None),
        ("--3--5--", None),
    ],
)
def test_more_ways_to_write_a_chord_line(line, chords):
    assert chord_line(line) == chords


def test_the_capo_beside_the_key_or_the_tuning():
    c = read_chart("Key: G  Capo: 2\nG D Em C\n")
    assert (c.key, c.capo) == ("G", 2)
    c = read_chart("Tuning: standard, capo 3\nG D\n")
    assert (c.tuning, c.capo) == ("standard", 3)


def test_lyrics_that_look_like_labels_stay_lyrics():
    c = read_chart("and she said:\nG D Em C\nTuning in the dark\n")
    assert [s.name for s in c.sections] == ["Part 1"] and c.tuning is None


def test_repeats_after_a_bracketed_name_and_chordpro_comments_in_any_language():
    c = read_chart("[Chorus] x2\nG D\n")
    assert c.sections[0].chords == ["G", "D"] * 2
    c = read_chart("{c: Estribillo}\n[G]la [D]la\n{c: Play it softly}\n")
    assert [s.name for s in c.sections] == ["Estribillo"]


@pytest.mark.parametrize(
    ("tuning", "offset"),
    [
        ("E A D G B E", 0),
        ("Eb Ab Db Gb Bb Eb", -1),
        ("D A D G B E", 0),
        ("D G C F A D", -2),
        ("half step down", -1),
        ("Eb standard", -1),
        ("whole step down", -2),
        ("drop C#", -1),
        ("standard", 0),
        ("D G D G B D", None),
        (None, None),
    ],
)
def test_tuning_offset(tuning, offset):
    assert tuning_offset(tuning) == offset


def test_chart_files_in_other_encodings(tmp_path):
    text = "[Br\u00fccke]\nG  D\n"
    for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
        f = tmp_path / f"chart-{enc}.txt"
        f.write_bytes(text.encode(enc))
        assert read_chart_file(f).sections[0].name == "Br\u00fccke", enc
    with pytest.raises(ValueError, match="not a text file"):
        decode_chart(bytes(range(256)) * 20)
