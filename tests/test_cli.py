import json

import pytest

from ai_playalong import __version__, separation
from ai_playalong.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"ai-playalong {__version__}"


def test_chart_as_text_and_json(tmp_path, capsys):
    f = tmp_path / "chart.txt"
    f.write_text("Key: G\nCapo 2\n[Verse]\nG D Em C\n", encoding="utf-8")
    assert main(["chart", str(f)]) == 0
    assert capsys.readouterr().out.splitlines() == ["key G, capo 2", "Verse: G D Em C"]
    assert main(["chart", str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sections"][0]["chords"] == ["G", "D", "Em", "C"]


def test_a_chart_with_no_chords_fails(tmp_path, capsys):
    f = tmp_path / "chart.txt"
    f.write_text("only words", encoding="utf-8")
    assert main(["chart", str(f)]) == 1


def test_demo_then_align(tmp_path, capsys):
    assert main(["demo", str(tmp_path / "d")]) == 0
    assert "next: ai-playalong align" in capsys.readouterr().out
    assert main(["align", str(tmp_path / "d" / "stems"), "--chart", str(tmp_path / "d" / "chart.txt")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("key A")
    assert "chart moved +2 semitones" in out
    assert "G shape" in out
    assert "1 doubt to settle by ear:" in out
    assert out.rstrip().endswith("the audio sounds like G")


def test_align_json_without_a_chart(demo, capsys):
    assert main(["align", demo["stems"], "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["with_chart"] is False and r["chords"][0]["chord"] == "A"


def test_errors_exit_2(tmp_path, capsys, monkeypatch):
    assert main(["align", str(tmp_path / "missing")]) == 2
    assert "no such file" in capsys.readouterr().err
    monkeypatch.setattr(separation, "_demucs_installed", lambda: False)
    assert main(["separate", str(tmp_path / "a.mp3"), str(tmp_path / "out")]) == 2
    assert "ai-playalong[separate]" in capsys.readouterr().err


def test_an_unexpected_error_is_one_line_unless_debugging(tmp_path, capsys, monkeypatch):
    from ai_playalong import aligner

    def boom(*a, **k):
        raise KeyError("x")

    monkeypatch.setattr(aligner, "align", boom)
    assert main(["align", str(tmp_path)]) == 2
    assert capsys.readouterr().err.strip() == "ai-playalong: KeyError: 'x'"
    monkeypatch.setenv("AI_PLAYALONG_DEBUG", "1")
    with pytest.raises(KeyError):
        main(["align", str(tmp_path)])


def test_capo_without_a_chart_is_an_error(demo, capsys):
    assert main(["align", demo["stems"], "--capo", "2"]) == 2
    assert "need --chart" in capsys.readouterr().err


def test_chart_shows_what_it_did_not_read_as_chords(tmp_path, capsys):
    f = tmp_path / "chart.txt"
    f.write_bytes("Tuning: Eb Ab Db Gb Bb Eb\nTempo: 92\n[Br\u00fccke]\nG D\n".encode("cp1252"))
    assert main(["chart", str(f)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "key ?, capo -, tuning Eb Ab Db Gb Bb Eb",
        "Br\u00fccke: G D",
        "(not read as chords: Tempo: 92)",
    ]


def test_chart_from_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO("\ufeffG  C\n".encode())))
    assert main(["chart", "-"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "Part 1: G C"


def test_the_capo_left_out_is_a_note(demo, capsys):
    assert main(["align", demo["stems"], "--chart", demo["chart"], "--capo", "0"]) == 0
    assert (
        capsys.readouterr().out.rstrip().endswith("note: the chart fits the audio better +2 semitones from where it was placed (capo 2?)")
    )


@pytest.mark.parametrize(("s", "clock"), [(0, "0:00.0"), (59.96, "1:00.0"), (61.23, "1:01.2"), (600, "10:00.0")])
def test_clock(s, clock):
    from ai_playalong.cli import _clock

    assert _clock(s) == clock


def test_the_demo_wants_a_new_folder(tmp_path, capsys):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "chart.txt").write_text("my own chart", encoding="utf-8")
    assert main(["demo", str(tmp_path / "mine")]) == 2
    assert "not empty" in capsys.readouterr().err
    assert (tmp_path / "mine" / "chart.txt").read_text(encoding="utf-8") == "my own chart"


def test_an_empty_chart_name_is_an_error(demo, capsys):
    assert main(["align", demo["stems"], "--chart", ""]) == 2
    assert "needs a file name" in capsys.readouterr().err


def test_a_binary_file_is_not_a_chart(tmp_path, capsys):
    f = tmp_path / "song.wav"
    f.write_bytes(bytes(range(256)) * 20)
    assert main(["chart", str(f)]) == 2
    assert "not a text file" in capsys.readouterr().err


def test_one_semitone_is_singular(demo, capsys):
    assert main(["align", demo["stems"], "--chart", demo["chart"], "--capo", "1"]) == 0
    out = capsys.readouterr().out
    assert "chart moved +1 semitone\n" in out
    assert "better +1 semitone from" in out


def test_separate_lists_the_stems(tmp_path, capsys, fake_demucs):
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "a.wav", np.zeros(1000), 22050)
    assert main(["separate", str(tmp_path / "a.wav"), str(tmp_path / "out"), "--wav"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out] == ["drums", "bass", "vocals", "guitar", "piano", "other"]
    assert "-20.0 dB" in out[0] and out[0].endswith("drums.wav")
