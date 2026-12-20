from ai_playalong.chart import chord_line, is_chord, read_chart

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
    assert c.sequence[:2] == [("E", "Intro"), ("B", "Intro")]
    assert len(c.sequence) == 8 + 5 + 4 + 3


def test_lyrics_only_has_no_chords():
    assert read_chart("just lyrics here\nnothing to play").sections == []
    assert read_chart("").sections == []


def test_a_lyric_line_with_a_word_that_is_a_chord_is_still_lyrics():
    assert chord_line("A day in the life") is None
    assert chord_line("Am  G  (x2)") == ["Am", "G"]
    assert chord_line("e|--0--2--|") is None


def test_capo_and_x2():
    c = read_chart("Capo: 3rd fret\n\nG  D  x2\n")
    assert c.capo == 3
    assert c.sections[0].chords == ["G", "D", "G", "D"]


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
    c = read_chart("Chorus 2x: G D Em C\nVerse 2: Am F\nOut" + "ro: C\n")
    assert [s.name for s in c.sections] == ["Chorus", "Verse 2", "Out" + "ro"]
    assert c.sections[0].chords == ["G", "D", "Em", "C"]
    assert c.sections[1].chords == ["Am", "F"]


def test_loose_parentheses_and_invisible_characters():
    c = read_chart("[Intro]\n( D5(9)/C  G6/B  D )\u200b\n")
    assert c.sections[0].chords == ["D5(9)/C", "G6/B", "D"]


def test_transposed_and_as_a_dict():
    c = read_chart("Key: G\n[Verse]\nG  D/F#  Em\n")
    t = c.transposed(2)
    assert t.key == "A"
    assert t.sections[0].chords == ["A", "E/G#", "F#m"]
    assert c.to_dict() == {"key": "G", "capo": None, "sections": [{"name": "Verse", "chords": ["G", "D/F#", "Em"]}]}


def test_what_counts_as_a_chord():
    for ok in ["C", "C#m7", "Bb", "Fmaj7", "Gsus4", "D/F#", "A7+", "E7(9)", "Cdim", "F#m7(b5)"]:
        assert is_chord(ok), ok
    for no in ["Day", "And", "the", "Go", "C1234", "Hm"]:
        assert not is_chord(no), no
