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
    monkeypatch.setattr(separation.importlib.util, "find_spec", lambda name: None)
    assert main(["separate", str(tmp_path / "a.mp3"), str(tmp_path / "out")]) == 2
    assert "ai-playalong[separate]" in capsys.readouterr().err
