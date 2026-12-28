# Changelog

## Unreleased

- **The result has a contract.** `align` returns an `AlignResult` (`ai_playalong.result`: `TypedDict`s for the result and its parts), with a new field, `schema_version` (1), that goes up when a field is removed, renamed or changes meaning. Nothing else in the result changed: the same values, checked on the GuitarSet calibration split and on the synthesized songs.
- **Typed throughout**: mypy in strict mode runs in CI. `align` is now a short function over named steps (listen, place the chart, follow it or detect, join silences, spell, list the doubts).
- **A wrong third is found more often, with fewer false doubts.** A stretch's chord is now also set against itself with its other third (Am against A), on a chroma made from the square root of the spectrum, where a strummed chord's quiet third shows; and a chord that fits better than the chart's must also fit better on that chroma. Both margins were chosen on GuitarSet's calibration split. On the test split, wrong thirds found go from 30% to 46% and the doubts that are on the wrong chord from 26% to 38%, with 1.8 doubts a minute on a right chart instead of 2.1; a chord swapped for its relative is found about as often as before (39%, was 41%), at a better precision (36%, was 33%). The alignment itself is unchanged. `align` takes `third_margin` (0.04), and a doubt on the third carries its margin on that chroma, a smaller number than the others'.
- **Test songs that sound more like a guitar**: `ai_playalong.synth` can give each note twenty partials, as a plucked string has, and put noise or distortion on the guitar stem (`render(timbre="string", noise_db=10, drive=8)`). The demo is unchanged.
- **A benchmark on GuitarSet** ([`benchmarks/`](benchmarks/)): chords with and without a chart and the doubts on charts with one chord made wrong, scored with mir_eval beside plain DTW and madmom, on a calibration split and a test split by player. It can make the audio worse first (`--condition noise`, `distortion`), and counts how many doubts on a right chart GuitarSet's transcription of the playing bears out. The README publishes what 0.1.0 and the current code score on the test split.

## 0.1.0 (2026-12-20)

The first release: what a guitar practice app needed to play a song with the guitar muted and the chords scrolling.

- **`separate`**: Demucs `htdemucs_6s` stems with their loudness (the `separate` extra; ffmpeg on the PATH), with a timeout and Demucs's progress bar on a terminal.
- **`read_chart`**, **`read_chart_file`**: chord charts in plain text or ChordPro, in UTF-8, UTF-16 or Windows-1252: sections in brackets or as labels in any language, repeats on a line, on a section or in repeat bars, bar lines and `%`, key, capo and tuning lines, minor chords in lower case beside proper ones, tablature and remarks skipped, and the line each chord came from.
- **`align`**: the chart's chords on the song's timeline on a half-beat grid, each lasting at least a beat, with jumps for the repeats and tags a chart leaves out, moved by the chart's capo and tuning lines, with the doubts where chart and audio disagree (a chord the chart leaves out included), and a note when the chart fits better in another key (a capo left out); without a chart, the chords detected, inversions included.
- **`ai-playalong demo`**: a synthesized song with stems and a chart, to try it without a recording.
