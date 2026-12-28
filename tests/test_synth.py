"""The synthesizer the tests and the demo stand on: its timbres, and the noise and the distortion it can add."""

import numpy as np
import pytest

from ai_playalong.synth import SR, _note, dirty, render


def level(y, hz: float) -> float:
    """How loud a frequency is in one second of signal."""
    return float(np.abs(np.fft.rfft(y[:SR]))[int(round(hz))]) / (SR / 2)


def test_the_string_has_twenty_partials_and_the_plain_tone_four():
    string, plain = _note(57, SR, 0.0, "string"), _note(57, SR, 0.0)  # A3, 220 Hz
    assert level(string, 220) == pytest.approx(1.0, abs=0.01)
    # the fifth partial of A is C#: a major third the note itself brings along
    assert level(string, 1100) == pytest.approx(0.2, abs=0.01)
    assert level(string, 4400) == pytest.approx(0.05, abs=0.01)
    assert level(plain, 880) == pytest.approx(0.15, abs=0.01) and level(plain, 1100) < 0.001


def test_noise_comes_at_the_level_asked_and_distortion_keeps_the_loudness():
    y = _note(57, 2 * SR, 0.0)
    noisy = dirty(y, noise_db=10)
    assert 10 * np.log10(np.mean(y**2) / np.mean((noisy - y) ** 2)) == pytest.approx(10, abs=0.01)
    assert np.array_equal(dirty(y, noise_db=10), noisy) and not np.array_equal(dirty(y, noise_db=10, seed=1), noisy)
    driven = dirty(y, drive=8)
    assert np.sqrt(np.mean(driven**2)) == pytest.approx(np.sqrt(np.mean(y**2)), rel=1e-6)
    # an overdriven tone grows partials it did not have: the plain tone has no fifth
    assert level(driven, 1100) > 0.02 > level(y, 1100)
    assert np.array_equal(dirty(y), y)


def test_render_makes_only_the_guitar_worse():
    song = [("Verse", ["A", "Em"])]
    clean, truth = render(song)
    worse, same_truth = render(song, noise_db=10, drive=8)
    assert same_truth == truth
    assert np.array_equal(worse["bass"], clean["bass"]) and np.array_equal(worse["drums"], clean["drums"])
    assert not np.allclose(worse["guitar"], clean["guitar"], atol=0.01)
    string, _ = render(song, timbre="string")
    assert not np.allclose(string["guitar"], clean["guitar"], atol=0.01) and np.array_equal(string["drums"], clean["drums"])
    with pytest.raises(KeyError):
        render(song, timbre="organ")
